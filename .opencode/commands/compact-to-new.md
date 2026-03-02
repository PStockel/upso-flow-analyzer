---
description: Compress recent conversation into a key-learnings summary and start a new session using it as context.
agent: general
subtask: true
---

You are an AI assistant working inside OpenCode.

The user will provide a desired word limit as $ARGUMENT_1 for the summary

1. If $ARGUMENT_1 not an int(), stop operation.
1. Read the **full recent conversation** in this session, including both user and assistant messages.
1. Extract all **key learnings**: decisions, constraints, preferences, open questions, and any important technical or conceptual insights.
1. Write a **single coherent summary** of exactly $ARGUMENT_1 words, where $ARGUMENT_1 is the word limit specified by the user in their latest instruction. Use clear prose, not bullets.
1. Use this summary as the **canonical compressed context**.
1. Now **start a new session** whose initial context is this compressed summary, treating it as system-level context for all future messages in that new session.

Output a context block the user can paste into the new session:

______________________________________________________________________

CONTEXT FOR NEW CONVERSATION (COMPRESSED SUMMARY, N WORDS)

[Place the exact $ARGUMENT_1 word summary here]

NEXT STEPS

- Suggest 3–5 concrete next questions or tasks the user might want to continue with, using this context.

______________________________________________________________________

Only output this context block. Do not include any extra commentary.
