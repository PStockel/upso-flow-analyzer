# Automated Development-Review Cycle

This setup creates an automated workflow that cycles between code implementation and review using specialized agents.

## Overview

The **dev-review-cycle** agent orchestrates an automated workflow:

1. You provide requirements for Dagster changes
1. `@dagster_expert` implements the changes
1. `@reviewer` reviews the implementation
1. Cycle repeats until code is approved or max iterations reached
1. You receive a final summary

## Quick Start

### 1. Switch to the Agent

Use the **Tab** key to cycle through agents until you see `dev-review-cycle` in the bottom-right corner of the terminal.

```bash
<Tab>  # Press Tab to cycle agents
```

### 2. Give Instructions

Once in the dev-review-cycle agent, simply describe what you want:

```
Add input validation to the flow_fingerprint asset that checks for:
- Negative values in the signal data
- Missing required columns
- Data type consistency
```

### 3. Let It Run

The orchestrator will automatically:

- ✅ Invoke @dagster_expert to implement the validation
- ✅ Invoke @reviewer to check the implementation
- ✅ Fix any issues found by the reviewer
- ✅ Repeat until approved (max 3 cycles)
- ✅ Report final status to you

## Configuration

### Current Settings

Located in `.opencode/opencode.json`:

```json
{
  "agent": {
    "dev-review-cycle": {
      "steps": 10,           // Max tool iterations (allows ~3 dev-review cycles)
      "temperature": 0.3,    // Balanced creativity/determinism
      "mode": "primary"      // Switchable via Tab key
    }
  }
}
```

### Customization Options

**Adjust iteration limit:**

```json
"steps": 15  // More iterations = more review cycles
```

**Change review strictness:**

Edit `.opencode/agents/reviewer.md` to adjust what the reviewer focuses on.

**Modify stopping criteria:**

Edit `.opencode/prompts/dev-review-orchestrator.txt` to change when cycles stop (e.g., stop only on critical issues vs. any issues).

## Agents Involved

### dev-review-cycle (Orchestrator)

- **Type**: Primary agent
- **Role**: Coordinates the workflow
- **Location**: `.opencode/agents/dev-review-cycle.md`
- **Prompt**: `.opencode/prompts/dev-review-orchestrator.txt`

### dagster_expert (Developer)

- **Type**: Subagent
- **Role**: Implements Dagster code changes
- **Location**: `.github/agents/dagster_expert.agent.md`
- **Specialization**: Dagster best practices, naming conventions

### reviewer (Code Reviewer)

- **Type**: Subagent
- **Role**: Reviews code quality and best practices
- **Location**: `.opencode/agents/reviewer.md`
- **Read-only**: Cannot make changes, only provides feedback

## Navigation Between Sessions

When the orchestrator invokes subagents, they create child sessions. Navigate between them:

- **<Leader>+Right** (or your `session_child_cycle` keybind): Next child session
- **<Leader>+Left** (or `session_child_cycle_reverse`): Previous child session

This lets you inspect what each agent did during the workflow.

## Example Workflow

### Input

```
Refactor the sensor data processing asset to use polars instead of pandas
```

### What Happens

**Cycle 1:**

1. Orchestrator invokes `@dagster_expert`
1. dagster_expert refactors the code to use polars
1. Orchestrator invokes `@reviewer`
1. Reviewer finds: missing error handling, no tests

**Cycle 2:**
5\. Orchestrator invokes `@dagster_expert` with feedback
6\. dagster_expert adds error handling and tests
7\. Orchestrator invokes `@reviewer`
8\. Reviewer finds: minor documentation issues (not critical)

**Completion:**
9\. Orchestrator stops (no critical issues)
10\. Reports to you: "Refactoring complete after 2 cycles. Code reviewed and approved with minor documentation suggestions."

### Output

You receive:

- Summary of implementation
- Number of cycles completed
- Review status
- Any remaining minor suggestions

## What Gets Reviewed

The reviewer checks for:

- ✅ Dagster best practices and naming conventions
- ✅ Code quality and potential bugs
- ✅ Edge case handling
- ✅ Test coverage
- ✅ Performance implications
- ✅ Security considerations
- ✅ Documentation completeness

## Troubleshooting

### Agent not appearing when pressing Tab

Reload OpenCode or check that `.opencode/opencode.json` is valid JSON:

```bash
cat .opencode/opencode.json | jq .
```

### Cycles not stopping

Check the orchestrator prompt at `.opencode/prompts/dev-review-orchestrator.txt` and ensure termination logic is present.

### dagster_expert or reviewer not found

Ensure both agents exist:

```bash
ls .github/agents/dagster_expert.agent.md
ls .opencode/agents/reviewer.md
```

### Max iterations reached without approval

Increase the `steps` value in `.opencode/opencode.json` or adjust reviewer strictness.

## Files Created

```
.opencode/
├── opencode.json                           # Agent configuration
├── agents/
│   └── dev-review-cycle.md                 # Orchestrator agent definition
├── prompts/
│   └── dev-review-orchestrator.txt         # Orchestrator system prompt
└── agents/
    └── reviewer.md                          # Code reviewer (already existed)

.github/agents/
└── dagster_expert.agent.md                  # Dagster expert (updated)
```

## Benefits

1. **Automated Quality Control**: Every change is automatically reviewed
1. **Best Practices Enforcement**: Dagster conventions are enforced automatically
1. **Iterative Improvement**: Issues are caught and fixed in cycles
1. **Reduced Manual Review**: Less time spent on code review
1. **Consistent Standards**: Same review criteria applied to all changes
1. **Full Transparency**: You can inspect each agent's work in child sessions

## Tips

- Start with clear, specific requirements for best results
- Review the child sessions to understand what each agent did
- Adjust the `steps` limit based on your project's complexity
- Modify the reviewer to focus on your project's specific concerns
- Use this for any Dagster-related changes: assets, jobs, sensors, resources

## Limitations

- Maximum ~3 dev-review cycles (configurable via `steps`)
- Agents work in separate sessions (context must be passed explicitly)
- Best suited for focused changes rather than large refactors
- Review quality depends on the reviewer's prompt and model capabilities

## Need Help?

- Check the orchestrator prompt: `.opencode/prompts/dev-review-orchestrator.txt`
- Review agent definitions in `.opencode/agents/`
- Adjust configuration in `.opencode/opencode.json`
- Inspect child sessions using <Leader>+Right/Left navigation
