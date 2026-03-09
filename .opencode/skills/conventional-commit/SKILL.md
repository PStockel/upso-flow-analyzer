---
name: conventional-commit
description: Create well-formed conventional commit messages following project guidelines
license: MIT
compatibility: opencode
metadata:
  audience: developers
  workflow: git
---

# Conventional Commit Skill

## What I do

- Generate properly formatted conventional commit messages
- Ensure compliance with project's commit guidelines
- Validate commit message structure and types
- Suggest appropriate scopes for different parts of the codebase
- Provide examples and guidance for commit best practices

## Workflow:

1. First create a draft commit message based on the changes made.
1. Ask the user to review and confirm the commit message.
1. If the user requests changes, update the commit message accordingly.
1. Once confirmed, return the final commit message for use in `git commit -m "<message>"`.

## Conventional Commit Format

```
<type>(<scope>): <description>
```

### Required Types

- **feat**: A new feature for the user
- **fix**: A bug fix
- **docs**: Documentation changes
- **test**: Adding or modifying tests
- **refactor**: Code refactoring without changing external behavior
- **perf**: Performance-related improvements
- **style**: Code style changes (formatting)
- **chore**: Routine tasks, maintenance, or refactors
- **build**: Changes related to the build system or external dependencies
- **ci**: Changes to the project's CI/CD configuration

### Project-Specific Scopes

**Common scopes for this upso-flow-analyzer project:**

- `fingerprint`: Flow fingerprint algorithms
- `autocalibration`: Autocalibration features
- `model`: ML models (autoencoders, ResNet, ViT)
- `datastorage`: Storage abstraction (local, Azure)
- `data`: Data models and loaders
- `utils`: Utility functions
- `api`: API endpoints
- `ui`: User interface
- `config`: Configuration files
- `pipeline`: Dagster pipelines
- `workflow`: Workflow definitions

### Description Rules

- Use **imperative mood** ("add feature" not "added feature")
- Keep it **concise** and **clear** (50 chars or less preferred)
- **Lowercase** first letter
- **No period** at the end
- Focus on **what** changed, not **how**

## Examples

### ✅ Good Examples

```bash
feat(fingerprint): add ResNet-based autoencoder
fix(datastorage): resolve Azure timeout issue  
docs(readme): improve project setup instructions
test(validation): add array equality checks
refactor(utils): extract common catalog functions
perf(model): optimize tensor operations
style: format code using ruff
chore(deps): update dependencies to latest versions
```

### ❌ Bad Examples

```bash
# Missing type
(fingerprint): add ResNet model

# Wrong tense
feat(fingerprint): added ResNet model

# Too vague
fix: bug fix

# Period at end
feat(fingerprint): add ResNet model.

# Uppercase description
feat(fingerprint): Add ResNet model
```

## Versioning Impact

Your commit type determines version bumps:

- **feat**: Minor version bump (1.2.0)
- **fix**: Patch version bump (1.1.1)
- **BREAKING CHANGE**: Major version bump (2.0.0)
- **chore/docs/test/style**: No version change

## Breaking Changes

For breaking changes, add `BREAKING CHANGE:` in the commit body:

```bash
git commit -m "feat(api): change response format

BREAKING CHANGE: API now returns arrays instead of objects"
```

## Best Practices

1. **One logical change per commit** - Don't mix features and fixes
1. **Atomic commits** - Each commit should be complete and functional
1. **Clear context** - Use scopes to indicate the affected area
1. **Imperative mood** - Commands like "add", "fix", "update"
1. **Present tense** - Describe what the commit does, not what was done
1. **No WIP commits** - Avoid "work in progress" commits in main history
1. **Squash when merging** - Clean up commit history in pull requests

## Pre-commit Integration

Always run quality checks before committing:

```bash
poe qc                    # Quick quality check with ruff
pre-commit run           # Run pre-commit hooks on staged files
```

Remember: If pre-commit makes automatic changes, stage them before committing!
