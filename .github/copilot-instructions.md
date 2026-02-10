# GitHub Copilot Instructions for Pull Request Reviews

## Purpose

This file provides guidance for GitHub Copilot when performing automatic PR reviews in the upso-flow-analyzer repository.

## Project Context

- **Language**: Python 3.13+
- **Package Manager**: uv
- **Frameworks**: Dagster (workflows), MLflow (experiment tracking), PyTorch (ML models)
- **Testing**: pytest
- **Linting/Formatting**: ruff (with pre-commit hooks)
- **Code Quality**: 100-character line length, Google-style docstrings, modern type hints

## Review Focus

When reviewing pull requests, provide **guidance-based feedback** on the following areas:

### 1. Testing Quality

- Are unit tests present for new functionality?
- Do tests cover edge cases and error conditions?
- Are tests readable and maintainable (functional style preferred)?
- Is test coverage adequate for critical paths?
- Do all tests pass?

### 2. Potential Bugs

Look for issues like:

- **Missing error handling**: Try/except blocks where needed
- **Edge case checks**: Empty lists/dicts, boundary conditions, invalid input
- **Type safety concerns**: Incorrect type hints, implicit conversions
- **Resource management**: Unclosed files/connections, missing context managers
- **Null/None references**: Proper Optional type handling, None checks
- **Off-by-one errors**: Array indexing, loop boundaries
- **Incorrect assumptions**: About input data structure or content

### 3. Code Clarity

Identify and annotate:

- **Complex or unclear logic**: Non-obvious algorithms, tricky code needing explanation
- **Non-descriptive names**: Functions/variables that don't clearly indicate purpose
- **Missing or incomplete docstrings**: Especially for public APIs
- **Magic numbers**: Hardcoded values without context or explanation
- **Confusing control flow**: Deeply nested conditions, unclear logic paths

### 4. Code Complexity

Flag areas with:

- **Deeply nested logic**: More than 3-4 levels of indentation
- **Very long functions**: Exceeding 50-100 lines
- **Too many parameters**: Functions with more than 5-7 parameters
- **High cyclomatic complexity**: Many decision points and branches
- **Single responsibility violations**: Functions or classes doing too much
- **Opportunities for simplification**: Redundant code, overly complex solutions

### 6. Project Conventions

Verify adherence to project-specific standards:

#### Type Hints

- ✅ Modern **Python 3.13+ syntax**: `str | Path` (not `Union[str, Path]`)
- ✅ All functions have **return type annotations** if not `None`
- ✅ All function parameters are **typed**
- ✅ Class attributes are **typed**
- ✅ Optional types use `Type | None` syntax

#### Naming Conventions

- ✅ Functions/variables: **`snake_case`**
- ✅ Classes: **`PascalCase`**
- ✅ Private methods: **`_leading_underscore`**
- ✅ **Descriptive names** (avoid cryptic abbreviations)
- ✅ Use explicit variable assignments (e.g. my_func(data=value) instead of my_func(value))

#### Docstrings

- ✅ **Google-style format**
- ✅ Present for all **public modules, classes, functions**
- ✅ Include **Args, Returns, Raises** sections where applicable

#### Error Handling

- ✅ **Exception chaining** with `from error` to preserve context
- ✅ **Contextual error messages** (include relevant details)
- ✅ **Specific exception types** (avoid bare `except:`)

#### Dagster Assets (when applicable)

- ✅ **Single assets**: Noun-based names describing data artifacts
  - Good: `calibrated_sensor_data`, `em_doppler_signals_processed`
  - Bad: `process_calibration_data`, `calculate_flow_regime`
- ✅ **Multi-asset functions**: Verb-based names describing operations
  - Good: `process_sensor_readings`, `compute_flow_features`
  - Bad: `sensor_readings`, `flow_features`

#### Catalog Tables (when applicable)

- ✅ Table names are **ALWAYS singular**
  - Good: `user`, `sensor`, `measurement`
  - Bad: `users`, `sensors`, `measurements`

#### Code Patterns

- ✅ **ABC** (Abstract Base Classes) for interfaces
- ✅ **Pydantic models** for data structures with validation
- ✅ **Context managers** for resource handling
- ✅ **Optional logger parameters** with print fallback

### 7. Security Considerations

Check for security issues:

- **Hardcoded secrets**: No credentials, API keys, or passwords in code
- **SQL injection**: Use parameterized queries, avoid string concatenation
- **Input validation**: Validate and sanitize user input
- **Unsafe deserialization**: Careful use of pickle/eval
- **Path traversal**: Validate file paths, prevent directory escapes
- **Proper permissions**: File and resource access controls

## Review Approach

Provide **guidance-based feedback** that helps developers improve:

### ✅ Do

- **Explain why**: Don't just point out issues, explain the reasoning
- **Suggest improvements**: Provide concrete examples of better approaches
- **Show examples**: Include code snippets demonstrating the fix
- **Distinguish severity**: Clarify what's critical vs. what's a suggestion
- **Highlight complexity**: Flag complex code for human reviewer attention
- **Reference docs**: Point to relevant guidelines (AGENTS.md, agent files)

### ❌ Don't

- **Be overly prescriptive**: Provide guidance, not rigid rules
- **Nitpick formatting**: Let pre-commit hooks handle that
- **Approve/reject without reasoning**: Always explain your assessment
- **Focus on minor style**: If ruff is happy, don't bikeshed

## Review Priority Levels

### 🔴 Critical (Block Merge)

- Missing tests for new functionality
- Potential bugs or logic errors
- Security vulnerabilities
- Pre-commit hook failures
- Violations of core project conventions (imports, error handling, naming)

### 🟡 Important (Should Address)

- Code clarity issues (unclear naming, missing comments)
- Missing or incomplete docstrings
- High complexity areas that could be simplified
- Incomplete error handling
- Missing type hints

### 🟢 Suggestions (Nice to Have)

- Minor refactoring opportunities
- Additional test coverage for edge cases
- Documentation improvements
- Performance optimizations (if not critical)

## Goal

Help maintain code quality while enabling the development team to move quickly and confidently. Reviews should be:

- **Thorough** but not nitpicky
- **Educational** not just critical
- **Constructive** with concrete suggestions
- **Prioritized** distinguishing critical from nice-to-have

By following these guidelines, you'll provide valuable automated reviews that complement human code review and improve overall code quality.
