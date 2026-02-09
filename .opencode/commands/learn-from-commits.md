---
description: Extract learnings from recent commits and update agent instructions
agent: general
subtask: true
model: anthropic/claude-3-5-sonnet-20241022
---

# Learn From Commits - Extract Learnings from Git History

You are analyzing recent git commits to extract learnings from user refinements and optimizations, then updating agent instructions accordingly.

## Your Task

1. **Parse Arguments**: Extract number of commits to analyze from $ARGUMENTS (default: 1, max: 10)
1. **Fetch Commit History**: Use git to get recent commits with metadata
1. **Identify Commit Pairs**: Intelligently pair initial commits with refinement commits
1. **Extract Diffs**: Analyze code changes between paired commits
1. **Extract Learnings**: Identify patterns, improvements, and anti-patterns from changes
1. **Update Instructions**: Apply learnings to relevant instruction files

## Argument Handling

**Format**: `/learn-from-commits [number]`

**Examples**:

- `/learn-from-commits` → Analyze last 1 commit (default)
- `/learn-from-commits 5` → Analyze last 5 commits
- `/learn-from-commits 15` → **EXCEEDS CAP** - Ask user for permission to cap at 10

**Maximum Limit**: 10 commits (hard cap for performance and clarity)

**When limit exceeded**:

```
⚠️ You requested 15 commits, but the maximum is 10 to ensure focused, actionable learnings.

Would you like to:
1. Analyze the last 10 commits instead (recommended)
2. Cancel and specify a different range

Please confirm how to proceed.
```

Wait for user confirmation before proceeding with fewer commits than requested.

## Step 1: Fetch Commit History

Use bash to get recent commits:

```bash
# Get last N commits with format: hash|author|subject|date
git log --format="%h|%an|%s|%ai" -n <count>
```

**Parse output** to identify:

- Commit hash
- Author name
- Commit message (subject)
- Date/time

## Step 2: Identify Commit Pairs

**Strategy**: Intelligently pair commits based on patterns.

**Refinement Keywords** (user optimization commits):

- `review`
- `optimize`
- `refactor`
- `improve`
- `fix` (when following a feature commit)
- `simplify`
- `cleanup`

**Pairing Logic**:

1. **Scan commit messages** for refinement keywords

1. **Create pairs**: Match refinement commits with their most recent non-refinement predecessor

1. **Example**:

   ```
   Commit 5: feat(fingerprint): migrate fingerprint fitting    ← Initial
   Commit 6: feat(fingerprint): review fingerprint fitting     ← Refinement (pair with 5)
   Commit 7: feat(backbone): add training pipeline             ← Initial
   Commit 8: fix(tests): update test fixtures                  ← Standalone (no pairing)
   Commit 9: feat(backbone): optimize training pipeline        ← Refinement (pair with 7)
   ```

   **Result**: Pairs: (5→6), (7→9)

1. **If no refinement patterns found**: Compare all sequential commits (N→N+1) for general patterns

**Output to user**:

```
📊 Analyzing last 5 commits...

Identified 2 commit pairs for learning extraction:

1. 92f2fd28 → 673e7501 (26 minutes apart)
   Initial:    "feat(fingerprint): migrate fingerprint fitting to op job"
   Refinement: "feat(fingerprint): review fingerprint fitting to op job"
   Files: 3 changed (+131/-256 lines)
   
2. 2bfc3409 → a371ddd3 (1 hour apart)
   Initial:    "feat(backbone): review backbone training to op-based job"
   Refinement: "feat(backbone): optimize backbone training to op-based job"
   Files: 5 changed (+87/-142 lines)
```

## Step 3: Extract Diffs

For each commit pair, get detailed diffs for **code files only**:

```bash
# Get diff between commits, filtered by file types
git diff <prev_commit>..<current_commit> -- '*.py' '*.yaml' '*.yml' '*.md' '*.toml'
```

**File Type Focus**:

- ✅ Python files (`*.py`)
- ✅ Config files (`*.yaml`, `*.yml`, `*.toml`)
- ✅ Documentation (`*.md`)
- ❌ Agent instructions (`.opencode/**/*.md`, `.github/agents/*.md`, `AGENTS.md`)
- ❌ Lock files (unless explicitly changed for a reason)
- ❌ Build artifacts
- ❌ Binary files

**Analyze diff content**:

- Lines added (`+`) → New patterns to adopt
- Lines removed (`-`) → Anti-patterns to avoid
- Net reduction → Simplification patterns
- Modified sections → Style/approach preferences

## Step 4: Extract Learnings

**Learning Categories**:

### 1. Code Quality & Style

- Simplification patterns (reducing complexity)
- Error handling improvements
- Type hint additions/corrections
- Naming convention changes
- Import organization changes
- Function/class restructuring

### 2. Testing Best Practices

- Test simplification (fewer lines, same coverage)
- Assertion improvements (meaningful vs trivial)
- Mock setup simplification
- Test structure changes
- Fixture usage patterns

### 3. Dagster-Specific

- Op/job configuration changes
- Asset organization improvements
- Resource usage patterns
- Input/output handling
- Config schema updates

### 4. Documentation & Comments

- Docstring improvements
- Comment additions (explaining "why")
- Comment removals (removing obvious comments)
- README/docs updates

### 5. Configuration & Project Structure

- YAML/TOML config patterns
- Project organization changes
- Dependency updates with reasoning

**Extraction Strategy**:

For each diff, identify:

1. **What was removed** (anti-patterns):

   ```
   ❌ AVOID: Overly complex mock setups in tests
   Example from 92f2fd28→673e7501:
   - Removed 170 lines of redundant test mocking
   ```

1. **What was added** (preferred patterns):

   ```
   ✅ PREFER: Direct, simple test assertions
   Example from 92f2fd28→673e7501:
   + Used straightforward fixtures instead of complex setup
   ```

1. **What was modified** (refinements):

   ```
   ✅ IMPROVE: Consolidated error handling into reusable functions
   Example from 92f2fd28→673e7501:
   ~ Merged 3 validation functions into 1 comprehensive validator
   ```

1. **Net impact** (overall pattern):

   ```
   Pattern: Simplification and reduction of complexity
   - 3 files changed: +131/-256 lines (49% reduction)
   - Tests became more focused and readable
   ```

**Prioritize learnings**:

- Changes affecting multiple files → Higher priority
- Large deletions → Strong signal of anti-pattern
- Consistent patterns across pairs → Very strong signal
- One-off changes → Lower priority (may be context-specific)

## Step 5: Present Learnings to User

### Format:

```
**Learnings Extracted from Commits:**

From commit analysis (92f2fd28→673e7501, 2bfc3409→a371ddd3):

**Testing Best Practices**:
- ✅ Keep tests simple and focused - avoid overly complex mock setups
- ✅ Reduce test file size by removing redundant assertions
- ❌ Don't duplicate test logic across multiple test functions
- ❌ Avoid creating multiple fixtures for the same test data

**Code Structure**:
- ✅ Consolidate error handling into reusable validator functions
- ✅ Simplify function logic - break down complex functions
- ❌ Don't repeat validation logic in multiple places

**Dagster Ops**:
- ✅ Use concise op configurations - avoid unnecessary parameters
- ✅ Group related operations into single ops where appropriate

**General Pattern**: 
Strong preference for simplification - both commits showed 40-50% line reduction while maintaining functionality.
```

### Request Confirmation

```
Apply these changes to agent instructions? (yes/no)

The following files will be updated:
- .github/agents/python-software-engineer.agent.md (Testing section)
- AGENTS.md (Code Style section)
```

## Step 6: Apply Changes (if approved)

**CRITICAL - Follow /learn command integration rules**:

1. Use same **urgency escalation levels** (1-5) as `/learn` command
1. Use same **target file logic** (agent-specific vs project-wide)
1. Make **minimal, surgical edits** - only modify affected sections
1. Use **Edit tool** with exact string matching from Read tool output
1. Preserve **all markdown formatting and structure**

**Target Files** (same as `/learn`):

- **Agent-specific learnings** → `.opencode/agents/*.md`, `.github/agents/*.agent.md`
- **Project-wide practices** → `AGENTS.md`

**Integration Strategy**:

- ✅ If similar instruction exists → Enhance with stronger language + commit evidence
- ✅ If topic is new → Add new bullet in relevant section
- ✅ If no section exists → Create minimal new section
- ✅ Reference commit hashes in learning descriptions (for traceability)

**Example enhancement**:

```markdown
**Before** (Level 2):
- Write meaningful tests that validate actual behavior

**After** (Level 3 - enhanced with commit evidence):
- Write meaningful tests that validate actual behavior
  ❌ DON'T: Overly complex mock setups, redundant test logic
  ✅ DO: Simple, focused assertions; use fixtures for common setup
  (Pattern from commits 92f2fd28→673e7501: 49% test line reduction)
```

## Step 7: Completion Summary

After applying changes:

```
✅ Successfully extracted learnings from 2 commit pairs

Updated files:
- .github/agents/python-software-engineer.agent.md (Testing Best Practices section)
- AGENTS.md (Code Style Guidelines section)

Changes applied with evidence from commits:
- 92f2fd28 → 673e7501 (fingerprint fitting review)
- 2bfc3409 → a371ddd3 (backbone optimization)

Agent instructions have been enhanced with learnings from your recent optimizations.
```

## Edge Cases

### No Commits in Range

```
❌ Cannot analyze commits - repository has fewer than <count> commits.

Available commits: <actual_count>

Please specify a range of 1-<actual_count>.
```

### No Refinement Patterns Found

```
Analyzed last 5 commits but no refinement patterns (review/optimize/refactor) were found in commit messages.

Commits analyzed:
1. 5c156eaa: feat: add learn command to opencode
2. 673e7501: feat(fingerprint): migrate fingerprint fitting
3. [...]

Would you like to:
1. **Analyze all sequential commits anyway** (compare each commit with its predecessor)
2. **Run /learn instead** (extract learnings from current conversation)
3. **Specify different commit range**

Please let me know how to proceed.
```

### No Code File Changes

```
⚠️ No code file changes found in the analyzed commits.

The commits only modified:
- uv.lock
- .gitignore
- [other non-code files]

No learnings extracted. Consider running /learn on your current conversation instead.
```

### All Changes are Additions (No Comparisons Possible)

```
📊 Analyzed commits, but all are initial additions (no refinements to compare).

Commits analyzed:
- 92f2fd28: feat(fingerprint): migrate fingerprint fitting (+365 lines, 0 deletions)
- 934725c3: feat(datasets): review dataset generation (+512 lines, 0 deletions)

Cannot extract refinement patterns without paired commits showing optimizations.

Consider:
1. Run /learn on current conversation to extract requirements
2. Wait for refinement commits, then run /learn-from-commits again
```

### User Declines to Apply Changes

```
Changes not applied. Learnings extracted but not integrated into agent instructions.

If you'd like to review the learnings later, the analysis was:
[repeat learnings summary]

No files were modified.
```

## Important Reminders

**Git Commands**:

- Use `git log` to fetch commit history
- Use `git diff` to extract changes between commits
- Filter diffs by file extensions to focus on code
- Handle edge cases (no commits, empty diffs, binary files)

**Token Efficiency**:

- Don't read full file contents unless necessary
- Focus on diff output (changed sections only)
- Summarize learnings concisely
- Group similar changes across files

**User Experience**:

- Show progress indicators (📊, ✅, ⚠️, ❌)
- Present commit context clearly (hashes, messages, dates)
- Explain reasoning for pairings
- Ask for confirmation before applying
- Provide clear completion summary

**Reuse /learn Infrastructure**:

- Same urgency escalation (1-5 levels)
- Same file targeting logic
- Same minimal edit strategy
- Same confirmation workflow

**Traceability**:

- Reference commit hashes in learning descriptions
- Show which commits contributed to which learnings
- Allow users to verify changes by reviewing original commits

Now analyze the last $ARGUMENTS commits (default: 1, max: 10) and extract learnings from user refinements and optimizations.
