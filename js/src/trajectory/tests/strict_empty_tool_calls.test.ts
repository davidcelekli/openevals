import { describe, expect, it } from "vitest";
import { AIMessage, HumanMessage } from "@langchain/core/messages";

import { createTrajectoryMatchEvaluator } from "../match.js";
import { ToolArgsMatchMode } from "../../types.js";

const toolArgsMatchModes: ToolArgsMatchMode[] = [
  "exact",
  "ignore",
  "subset",
  "superset",
];

const answer = (toolCalls?: unknown[]) => [
  { role: "user", content: "What is the capital of France?" },
  toolCalls === undefined
    ? { role: "assistant", content: "Paris." }
    : { role: "assistant", content: "Paris.", tool_calls: toolCalls },
];

const weatherCall = {
  function: { name: "get_weather", arguments: '{"city":"Paris"}' },
};

describe("strict trajectory match with an empty tool_calls list", () => {
  it.each(toolArgsMatchModes)(
    "treats an empty tool_calls list like no tool calls (%s args)",
    async (toolArgsMatchMode) => {
      const evaluator = createTrajectoryMatchEvaluator({
        trajectoryMatchMode: "strict",
        toolArgsMatchMode,
      });

      const emptyVsMissing = await evaluator({
        outputs: answer([]),
        referenceOutputs: answer(),
      });
      const missingVsEmpty = await evaluator({
        outputs: answer(),
        referenceOutputs: answer([]),
      });

      expect(emptyVsMissing.score).toBe(true);
      expect(missingVsEmpty.score).toBe(true);
    }
  );

  it("matches LangChain messages against a reference with tool_calls: []", async () => {
    const evaluator = createTrajectoryMatchEvaluator({
      trajectoryMatchMode: "strict",
    });

    const result = await evaluator({
      outputs: [
        new HumanMessage("What is the capital of France?"),
        new AIMessage("Paris."),
      ],
      referenceOutputs: answer([]),
    });

    expect(result.score).toBe(true);
  });

  it.each(toolArgsMatchModes)(
    "still fails when only one side made a tool call (%s args)",
    async (toolArgsMatchMode) => {
      const evaluator = createTrajectoryMatchEvaluator({
        trajectoryMatchMode: "strict",
        toolArgsMatchMode,
      });

      const emptyVsCall = await evaluator({
        outputs: answer([]),
        referenceOutputs: answer([weatherCall]),
      });
      const callVsEmpty = await evaluator({
        outputs: answer([weatherCall]),
        referenceOutputs: answer([]),
      });

      expect(emptyVsCall.score).toBe(false);
      expect(callVsEmpty.score).toBe(false);
    }
  );
});
