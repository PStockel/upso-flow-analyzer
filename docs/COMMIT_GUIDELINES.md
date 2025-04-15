# Commit Guidelines

## Overview

These are the commit guidelines for this repo! We follow the Conventional Commits specification, a lightweight convention on top of commit messages. The commit messages play a crucial role in determining the project version for a new release and are used to generate the CHANGELOG.

## Commit Message Structure

A commit message consists of a **header**, an optional **body**, and an optional **footer**. The header has a special format that includes a **type**, an **optional scope**, and a **short description**:

```
<type>(<scope>): <description>
```

### Type

The **type** must be one of the following:

- **build**: Changes related to the build system or external dependencies.
- **chore**: Routine tasks, maintenance, or refactors.
- **ci**: Changes to the project's CI/CD configuration.
- **docs**: Documentation changes.
- **feat**: A new feature for the user.
- **fix**: A bug fix.
- **perf**: Performance-related improvements.
- **style**: Code style changes (formatting).
- **refactor**: Code refactoring without changing external behavior.
- **test**: Adding or modifying tests.

### Scope (Optional)

The **scope** provides additional context about the location of the change. It can be omitted if the change is general or affects multiple components.

### Description

The **description** is a concise, present-tense summary of the change. It should be clear and easy to understand.

## Examples

Here are some examples of well-formed commit messages:

- **feat(user-auth): add social media login options**
- **fix(api): resolve issue with incorrect response format**
- **chore: update dependencies to latest versions**
- **docs(readme): improve project setup instructions**
- **style: format code using black**
- **test(unit): add test coverage for module X**
- **ci: configure GitHub Actions for continuous integration**

## Committing Changes

When making changes, please follow these guidelines:

<ol>
    <li><strong>Separate changes</strong>: If a commit includes multiple changes, try to group them logically and make separate commits.</li>
    <li><strong>Be clear and concise</strong>: Write clear and concise commit messages. Avoid unnecessary details in the header.</li>
    <li><strong>Use imperative mood</strong>: Write the description in the imperative mood, e.g., "fix bug" instead of "fixed bug."</li>
    <li><strong>Avoid WIP commits</strong>: To have a clean GIT history, please avoid _WIP_ commits or other commits that are not conventional commits. If the Git history contains commits that are not conventional commits, your changes should be squashed when the pull request is merged.</li>
</ol>
## Versioning and Changelog

The version number for a new release is determined based on the types of commits since the last release. Follow semantic versioning (major.minor.patch). The CHANGELOG is automatically generated from commit messages.

## Examples

Here are some examples of versioning based on commit messages:

- **feat**: Increment the minor version (1.2.0).
- **fix**: Increment the patch version (1.1.1).
- **chore**: No version change.

For more details, refer to the [Conventional Commits Specification](https://www.conventionalcommits.org/en/v1.0.0/).

## Using Pre-Commit

Pre-commit hooks are used to automatically check and format your code before it is committed. This helps maintain code quality and consistency across the repository. We use the following pre-commit hooks:

- **ruff**: Linting, Formatting and Security checks for Python code.
- **mdformat**: Validate Markdown files.
- **check yaml**: Validate YAML files.
- **check json**: Validate JSON files.
- **check toml**: Validate TOML files.
- **fix end of files**: Ensure files end with a newline.
- **no-commit-to-branch**: Protects main & develop branch from direct commits.
- **check-added-large-files**: Checks that no files larger than 5000kb are committed
- **checkmake**: Validate Makefiles.
- **nbqa**: Validate and format Markdown cells in notebooks.

Pre-commit will automatically make formatting changes to your code, which you can stage before committing. If it can not resolve the issues automatically, it will return notes on what has to be changed to fulfill the defined coding standards.

Please make sure you resolve all issues before committing.

If you want to perform a **quick quality check** at any time, run

```sh
make qc
```

or, if you want ruff to automatically fix everything it can (including formatting), run

```sh
make qc_fix
```

*BUT: Even though, tools like ruff can take care of many issues on their own, please make sure
to have a look at the automatic changes before committing to prevent unexpected behaviour.*

### Installing Pre-Commit Hooks

The configuration for pre-commit is already present in the repository. To set up pre-commit, run the following command:

```sh
pre-commit install
```

This will install the pre-commit hooks defined in the configuration file. These hooks will automatically run checks on your code before you make a commit, helping to maintain code quality and adherence to the guidelines.

### Manually Running Pre-Commit Hooks

You can manually run pre-commit hooks on staged files using:

```sh
pre-commit run
```

To run pre-commit hooks on all files, use:

```sh
pre-commit run --all-files
```

Thank you for following these commit guidelines! 🚀✨
