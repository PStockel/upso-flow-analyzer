# Branching Policy

## Introduction

This document outlines the branching policy for our GitHub repository. Following these guidelines, in combination with our [Commit Guidelines](COMMIT_GUIDELINES.md), will help us maintain a clean and organized commit history, making collaboration easier and more efficient.

## Branching Strategy

We use a simplified branching strategy with the following branch types:

- `main`: The stable branch containing production-ready code. All changes are merged here via pull requests.
- `feature/*`: Branches for developing new features.
- `fix/*`: Branches for fixing bugs and urgent issues.
- Other branch prefixes may be reasonable, e.g. `docs/*` or `chore/*`. Use the commit types as a guide to choose the best prefix.

## Branching Best Practices

### 1. Use Descriptive Branch Names

Branch names should be descriptive and follow a consistent naming convention. Use '\_' to separate words in the branch names. Examples:

- `feature/add_login`
- `fix/fix_header`
- `fix/patch_security_vulnerability`

### 2. Keep Branches Short-Lived

Branches should be short-lived and merged back into `main` as soon as the work is complete. This minimizes merge conflicts and keeps the commit history clean.

### 3. Regularly Sync with `main`

Regularly pull changes from the `main` branch to keep your feature or fix branch up-to-date. This helps avoid large merge conflicts when it's time to integrate your changes.

### 4. Commit Often, But Meaningfully

Commit changes often to avoid losing work, but ensure each commit is meaningful and represents a logical unit of work. Use clear and concise commit messages.

### 5. Review and Test Before Merging

Before merging any branch into `main`, ensure the code has been tested and reviewed via a [Pull Request](PR_GUIDELINES.md). This helps maintain the stability and quality of the codebase.

### 6. Use Pull Requests

Use pull requests for merging changes into `main`. This allows team members to review the code and discuss any potential issues before integration.

### 7. Delete Merged Branches

Once a branch has been merged, delete it to keep the repository clean and avoid confusion.

### 8. Avoid Direct Commits to `main`

Direct commits to the `main` branch should be avoided. All changes should go through pull requests and be thoroughly tested before being merged into `main`.

## Conclusion

Following these branching guidelines will help us maintain a clean and organized repository, making collaboration more efficient and reducing the likelihood of merge conflicts. Happy coding!
