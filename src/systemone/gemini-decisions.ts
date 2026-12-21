import type { Decisions } from "@google/genai";
import {
  convertSystemOneDecisionRequest,
  type ConvertedDecisionRequest,
  type DecisionImage,
  type SystemOneDecisionRequest,
} from "./gemini-decisions-request";

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}
export class SystemOneDecisionResponseError extends Error {
  override name = "SystemOneDecisionResponseError";
}
export class SystemOneDecisionBlockedError extends SystemOneDecisionResponseError {
  override name = "SystemOneDecisionBlockedError";
  constructor(
    readonly blockReason: string,
    readonly blockReasonMessage?: string
  ) {
    super(blockReasonMessage || blockReason);
  }
}
function invalid(path: string): never {
  throw new SystemOneDecisionResponseError(`Invalid Gemini Decisions response: ${path}`);
}

type SystemOneAnswer =
  | Exclude<Decisions.Answer, { type: "noul" }>
  | { type: "noul"; noul: number; confidence?: number }
  | ({ type: string } & Record<string, unknown>);
interface SystemOneDecisionResponse {
  model: string;
  answers: Record<string, SystemOneAnswer>;
  usage: { input_tokens: number; output_tokens: number };
}
export class SystemOneToGeminiDecisionsConverter {
  convertRequest(
    request: SystemOneDecisionRequest,
    images: ReadonlyMap<string, DecisionImage> = new Map()
  ): ConvertedDecisionRequest {
    return convertSystemOneDecisionRequest(request, images);
  }

  convertResponse(
    response: Decisions.CreateDecisionResponse,
    request: ConvertedDecisionRequest
  ): SystemOneDecisionResponse {
    const { answers, usage, prompt_feedback } = response;
    if (typeof prompt_feedback?.block_reason === "string" && prompt_feedback.block_reason) {
      throw new SystemOneDecisionBlockedError(
        prompt_feedback.block_reason,
        prompt_feedback.block_reason_message
      );
    }
    if (!isRecord(answers) || Object.keys(answers).length === 0) invalid("answers");
    const input = usage?.total_input_tokens;
    if (typeof input !== "number" || !Number.isSafeInteger(input) || input < 0)
      invalid("usage.total_input_tokens");
    const output = usage?.total_output_tokens ?? 0;
    if (typeof output !== "number" || !Number.isSafeInteger(output) || output < 0)
      invalid("usage.total_output_tokens");

    const mappingById = new Map(request.mapping.map(m => [m.id, m]));
    // Pass upstream answers through verbatim; only reverse gateway-side ID/legend rewrites.
    const result = Object.entries(answers).map<readonly [string, SystemOneAnswer]>(
      ([id, answer]) => {
        const mapped = mappingById.get(id);
        const key = mapped ? mapped.originalId : id;
        if (isRecord(answer)) {
          const rawLegend = (answer as Record<string, unknown>).legend;
          if (mapped?.question.type === "score" && mapped.originalLevels && isRecord(rawLegend)) {
            const { criteria } = mapped.question;
            const { originalLevels } = mapped;
            const legend = Object.fromEntries(
              Object.entries(rawLegend).map(([k, v]) => {
                const idx = Number(k);
                return Number.isInteger(idx) &&
                  String(idx) === k &&
                  idx >= 0 &&
                  idx < originalLevels.length &&
                  v === criteria[idx]
                  ? [k, originalLevels[idx]]
                  : [k, v];
              })
            );
            return [key, { ...answer, legend } as SystemOneAnswer] as const;
          }
          return [key, { ...answer } as SystemOneAnswer] as const;
        }
        return [key, answer as SystemOneAnswer] as const;
      }
    );
    return {
      model: request.body.model,
      answers: Object.fromEntries(result),
      usage: { input_tokens: input, output_tokens: output },
    };
  }
}
