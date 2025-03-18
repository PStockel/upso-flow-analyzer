# How to Do a Pull Request / Review

## Creating a Pull Request

### 1. Ensure Your Branch is Up-to-Date

Before creating a pull request, make sure your branch is up-to-date with the `develop` branch. Preferably, rebase your branch on `develop` to keep a clean commit history.

```sh
git checkout develop
git pull origin develop
git checkout <your-branch>
git rebase develop
```

If there are conflicts when trying to rebase, merging via `git merge develop` is acceptable.

### 2. Push Your Changes

Push your changes to the remote repository. If the origin is already set, you can simply use:

```sh
git push
```

Otherwise, specify the origin:

```sh
git push origin <your-branch>
```

### 3. Create the Pull Request

Navigate to the GitHub repository and click on "New pull request".

**Caution:** The default target branch is `main`. Change this to `develop`. Select your branch and the `develop` branch as the base. Provide a clear and descriptive title and description for your pull request.

### 4. Add Reviewers

Add at least one team member as a reviewer to your pull request. This allows them to review your code and provide feedback.

## Reviewing a Pull Request

### 1. Navigate to the Pull Request

Go to the GitHub repository and navigate to the "Pull requests" section. Select the pull request you have been assigned to review.

### 2. Review the Code

Carefully review the code changes. Check for:

- Code quality and readability
- Adherence to coding standards and guidelines
- Functionality and correctness
- Potential bugs or issues
- Understandability of the code and adequacy of documentation
- Presence of tests for new functionality

### 3. Add Comments

If you find any issues or have suggestions, add comments to the relevant lines of code. Be constructive and provide clear explanations.

**Note:** Comments need to be published in GitHub before anyone can see them via the "Review changes" button.

### 4. Approve or Request Changes

Once you have reviewed the code, you can either approve the pull request or request changes. If you request changes, provide clear instructions on what needs to be addressed and notify the code owner to resolve the comments. If new changes were pushed, start again at **2. Review code** and check, if all questions and change requests were taken care of. If so, resolve the comments.

### 5. Merge the Pull Request

If the pull request is approved and all issues have been addressed, you can merge the pull request into the `develop` branch. Make sure to delete the source branch after merging to keep the repository clean.

# Conclusion

Following these pull request guidelines will help us maintain a clean and well tested repository, making collaboration easier and reducing the likelihood of bugs and other problems. Happy coding!
