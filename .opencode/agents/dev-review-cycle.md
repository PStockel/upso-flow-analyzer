---
description: Automated dev-review cycle using dagster_expert and reviewer
mode: primary
color: '#00D9FF'
model: claude-opus-4.5
---

# Development-Review Cycle Orchestrator

This agent orchestrates an automated development and code review workflow.

## How It Works

1. **You provide requirements** for Dagster-related changes
1. **Agent invokes `@dagster_expert`** to implement the changes
1. **Agent invokes `@reviewer`** to review the implementation
1. **Agent analyzes feedback** and determines if improvements are needed
1. **Cycles continue** until code is approved or max iterations reached
1. **You receive a final summary** of all changes and review status

## Usage

Switch to this agent using the Tab key, then describe what you need:

```
Add validation to the flow fingerprint asset that checks for negative values
```

The agent will automatically:

- Implement the feature via @dagster_expert
- Review it via @reviewer
- Fix any issues found
- Iterate until approved
- Report back to you

## Configuration

- **Max cycles**: 3 dev-review iterations (configurable via `config.yaml` under `review.max_cycles`)
- **Early termination**: Stops when reviewer approves
- **Full automation**: No manual intervention needed between cycles

## What Gets Reviewed

- Dagster best practices and naming conventions
- Code quality and potential bugs
- Test coverage and edge cases
- Documentation completeness
- Security and performance

## Navigation

When subagents create child sessions, navigate between them using:

- **Ctrl+Right**: Cycle to next child session
- **Ctrl+Left**: Cycle to previous child session

This lets you inspect what each agent did during the cycle.

Read @.opencode/prompts/dev-review-orchestrator.txt for additional instructions.
