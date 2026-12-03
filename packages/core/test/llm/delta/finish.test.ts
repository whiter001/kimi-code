// Historical coverage: issue #4964 and #4997; PR #5006 and #5012.
import { describe, expect, it, vi } from 'vitest';

import { openAIProtocol } from '#/llm/builtin/protocol/openai/index';
import { openAIResponsesProtocol } from '#/llm/builtin/protocol/openai-responses/index';

import {
  aimockEndpoint,
  doneOutcome,
  failedOutcome,
  openAIChunk,
  openAICompletion,
  rawMockResponse,
  runGenerate,
  sdkReply,
  testModule,
  useAimockServer,
} from '../harness';

describe('LLM delta finish boundaries', () => {
  const server = useAimockServer();

  it('as a user, I want incomplete streams to fail while non-streaming responses can complete without a finish event', async () => {
    server().llm.on({ predicate: () => true }, (request) => rawMockResponse(
      'openai-chat',
      request.stream === true
        ? { sse: { events: [openAIChunk({ content: 'incomplete text' })] } }
        : { json: openAICompletion({ content: 'completed text' }) },
    ));

    const incomplete = failedOutcome((await runGenerate(openAIProtocol, {
      module: testModule(),
      endpoint: aimockEndpoint(server().url),
    })).outcome);
    expect(incomplete.error).toMatchObject({
      kind: 'provider',
      retryable: true,
      message: expect.stringContaining('without a finish event'),
    });

    const nonStreaming = doneOutcome((await runGenerate(openAIProtocol, {
      module: testModule(),
      endpoint: aimockEndpoint(server().url),
      stream: false,
    })).outcome);
    expect(nonStreaming.message.content).toEqual([{ type: 'text', text: 'completed text' }]);
  });

  it('as a user, I want a finished stream that stays open to settle without losing trailing usage', async () => {
    vi.useFakeTimers();
    try {
      let streamSignal: AbortSignal | undefined;
      const chunks = (async function* () {
        yield openAIChunk({ content: 'complete summary' });
        yield openAIChunk({}, { finishReason: 'stop' });
        yield {
          choices: [],
          usage: { prompt_tokens: 8, completion_tokens: 2 },
        };
        await new Promise<void>((resolve) => {
          streamSignal?.addEventListener('abort', () => resolve(), { once: true });
        });
      })();
      let ended = false;
      const pending = runGenerate(openAIProtocol, {
        module: testModule(),
        onEvent: (event) => {
          if (event.type === 'llm.ended') ended = true;
        },
        endpoint: {
          ...aimockEndpoint('http://example.test'),
          clientFactory: () => ({
            chat: {
              completions: {
                create: (_params: unknown, options: { signal?: AbortSignal }) => {
                  streamSignal = options.signal;
                  return sdkReply(chunks);
                },
              },
            },
          }),
        },
      });

      await vi.advanceTimersByTimeAsync(1_000);
      expect(ended).toBe(true);
      const outcome = doneOutcome((await pending).outcome);
      expect(outcome.message.content).toEqual([{ type: 'text', text: 'complete summary' }]);
      expect(outcome.finish).toEqual({ finishReason: 'completed', rawFinishReason: 'stop' });
      expect(outcome.usage).toMatchObject({ inputOther: 8, output: 2 });
      expect(streamSignal?.aborted).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it('as a user, I want trailing chunks to use a fixed drain deadline', async () => {
    vi.useFakeTimers();
    try {
      let streamSignal: AbortSignal | undefined;
      let releaseDrain: () => void = () => {};
      const drain = new Promise<void>((resolve) => {
        releaseDrain = () => resolve();
      });
      let markDrainStarted: () => void = () => {};
      const drainStarted = new Promise<void>((resolve) => {
        markDrainStarted = () => resolve();
      });
      let markDrainWaiting: () => void = () => {};
      const drainWaiting = new Promise<void>((resolve) => {
        markDrainWaiting = () => resolve();
      });
      const chunks = (async function* () {
        yield openAIChunk({ content: 'complete summary' });
        yield openAIChunk({}, { finishReason: 'stop' });
        markDrainStarted();
        await drain;
        yield { choices: [] };
        markDrainWaiting();
        await new Promise<void>((resolve) => {
          streamSignal?.addEventListener('abort', () => resolve(), { once: true });
        });
      })();
      let ended = false;
      const pending = runGenerate(openAIProtocol, {
        module: testModule(),
        onEvent: (event) => {
          if (event.type === 'llm.ended') ended = true;
        },
        endpoint: {
          ...aimockEndpoint('http://example.test'),
          clientFactory: () => ({
            chat: {
              completions: {
                create: (_params: unknown, options: { signal?: AbortSignal }) => {
                  streamSignal = options.signal;
                  return sdkReply(chunks);
                },
              },
            },
          }),
        },
      });

      await drainStarted;
      await vi.advanceTimersByTimeAsync(900);
      releaseDrain();
      await drainWaiting;
      await vi.advanceTimersByTimeAsync(100);
      expect(ended).toBe(true);
      expect(doneOutcome((await pending).outcome).finish?.finishReason).toBe('completed');
      expect(streamSignal?.aborted).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it('as a user, I want decoder failures to close the response iterator', async () => {
    let closed = false;
    const chunks = (async function* () {
      try {
        yield { type: 'response.output_text.delta' };
      } finally {
        closed = true;
      }
    })();
    const { outcome } = await runGenerate(openAIResponsesProtocol, {
      module: testModule(),
      endpoint: {
        ...aimockEndpoint('http://example.test'),
        clientFactory: () => ({
          responses: { create: () => sdkReply(chunks) },
        }),
      },
    });

    expect(failedOutcome(outcome).error.message).toContain('response.output_text.delta.delta');
    expect(closed).toBe(true);
  });

  it('as a user, I want a provider error frame to preserve partial content and omit synthetic finish events', async () => {
    server().llm.on({ predicate: () => true }, rawMockResponse('openai-responses', {
      headers: { 'x-request-id': 'req-stream-error' },
      sse: {
        events: [
          { type: 'response.output_text.delta', delta: 'partial' },
          { type: 'error', code: 'server_error', message: 'stream failed' },
        ],
      },
    }));

    const result = await runGenerate(openAIResponsesProtocol, {
      module: testModule(),
      endpoint: aimockEndpoint(server().url),
    });

    expect(result.outcome).toMatchObject({
      type: 'failed',
      error: { kind: 'status', message: 'stream failed', retryable: true },
      message: {
        role: 'assistant',
        content: [{ type: 'text', text: 'partial' }],
        attributes: { source: 'salvaged' },
      },
    });
    expect(result.events.some((event) => event.type === 'llm.delta.timing')).toBe(true);
    expect(result.events.some((event) => event.type === 'llm.delta.finish')).toBe(false);
    expect(result.events.at(-1)).toMatchObject({ type: 'llm.ended', outcome: { type: 'failed' } });
  });
});
