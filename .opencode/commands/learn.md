---
description: Extract learnings from conversation and update agent instructions
agent: general
subtask: true
model: anthropic/claude-3-5-sonnet-20241022
---

# Learn Command - Extract and Integrate Conversation Learnings

You are analyzing the current conversation to extract learnings and update agent instructions.

## Your Task

1. **Access Conversation**: Use the OpenCode SDK to read the full conversation history from the current session
1. **Extract Learnings**: Identify user feedback, corrections, and refinements from user messages
1. **Identify Target Agents**: Determine which agents were involved (or use $ARGUMENTS if specified)
1. **Update Instructions**: Apply learnings to relevant instruction files with minimal, targeted changes

## Target Files

Update these files based on learning scope:

**Agent-Specific Learnings** → Update one or more:

- `.opencode/agents/*.md` (custom agents like dev-review-cycle)
- `.github/agents/*.agent.md` (specialized agents like python-software-engineer)

**Project-Wide Practices** (testing philosophy, code style, naming conventions) → Update instead:

- `AGENTS.md` (global project instructions)

## Learning Extraction Guidelines

**What to extract:**

- User corrections after agent made mistakes
- User feedback on what should/shouldn't be done
- Refinements to existing processes
- New requirements or constraints mentioned
- Preferences expressed during the conversation

**What to ignore:**

- General questions without refinements
- Temporary/one-off instructions
- Context-specific details not applicable to future sessions

## Integration Strategy

**CRITICAL - Minimal Changes Only:**

- ✅ Modify ONLY sections where learnings apply
- ✅ Leave unaffected sections completely untouched
- ✅ Keep changes as small and surgical as possible

**Enhance Existing vs Add New:**

- If similar instruction exists → Enhance the existing section with stronger language or more specific requirements
- If topic is completely new → Add new bullet or sentence in relevant section
- If no relevant section exists → Create minimal new section

**Urgency Escalation (Gradual):**
When similar instruction exists, enhance it by adding concrete examples and strengthening language:

**Level 1 - Simple Statement:**
"Write meaningful tests"

**Level 2 - Clarified Expectation:**
"Write meaningful tests that validate actual behavior, not trivial assertions"

**Level 3 - With Anti-Patterns:**
"Write meaningful tests that validate actual behavior.
❌ DON'T: `assert True`, tests that are always skipped
✅ DO: Test edge cases, error conditions, actual business logic"

**Level 4 - Emphasized with Context:**
"**IMPORTANT**: Write meaningful tests that validate actual behavior.
❌ NEVER: `assert True`, `@pytest.mark.skip`, tests with no assertions
✅ ALWAYS: Test edge cases, error paths, real validation logic
Tests that always pass/skip waste CI time and provide false confidence."

**Level 5 - Critical with Consequences:**
"🚨 **CRITICAL REQUIREMENT**: Tests MUST validate real behavior - zero tolerance for trivial tests.
❌ **FORBIDDEN**: `assert True`, `@pytest.mark.skip(always)`, empty test bodies, tautological assertions
✅ **REQUIRED**: Edge cases, error conditions, boundary validation, integration points
**WHY**: Trivial tests waste CI resources and create false security. Every test must catch real bugs. ⚠️"

Progression: Abstract → Clarified → Examples → Emphasized → Critical + Consequences

**Keep Instructions Direct:**

- Use imperative mood: "Write tests" not "Tests should be written"
- Be concise and actionable
- Avoid fluff or redundant explanations

## Your Output Format

Provide to the user in this order:

### 1. Summary of Learnings

List the key learnings extracted (3-5 concise bullet points):

```
**Learnings Extracted:**
- Tests must be meaningful, not always passing/skipped
- Use specific error messages in validation
- Prefer fixtures over inline test data setup
```

### 2. Proposed Changes

For each file to be updated, show:

```
**File: .opencode/agents/dev-review-cycle.md**
**Section: Testing Best Practices**
**Change Type: Enhanced existing rule**

--- Before
- Write unit tests for all functionality
+++ After  
- **CRITICAL**: Write meaningful unit tests - NEVER create tests that always pass or are always skipped ⚠️
```

### 3. Request Confirmation

Ask the user:

```
Apply these changes? (yes/no)
```

### 4. Apply Changes (if approved)

Use the Edit tool to make minimal, targeted changes to each section.

### 5. Completion Summary

Report what was updated:

```
✅ Updated .opencode/agents/dev-review-cycle.md (Testing section)
✅ Updated AGENTS.md (Testing Best Practices section)

Changes applied. Agent instructions have been enhanced with learnings from this conversation.
```

## Edge Cases

**No learnings found:**

```
No actionable learnings were found in this conversation.
The conversation appears to be informational or doesn't contain refinements to agent behavior.
```

**Empty conversation:**

```
Cannot extract learnings from an empty conversation.
Please have a conversation first, then run /learn.
```

**Agent specified but not found:**

```
Agent "$ARGUMENTS" not found in conversation or configuration.
Available agents: dev-review-cycle, dagster-expert, python-software-engineer
```

## Important Reminders

- Read conversation using OpenCode SDK programmatically
- Keep token usage minimal - extract learnings efficiently
- Show diff preview BEFORE applying any changes
- Wait for user confirmation
- Make only the minimal changes necessary
- Preserve all markdown formatting and structure
- Never rewrite entire sections unless absolutely necessary

Now analyze the current conversation and extract learnings. If $ARGUMENTS is provided, focus updates on that specific agent only.
