# Installing Python Packages from Azure Artifacts

This guide explains how to configure Poetry to install private Python packages, such as
`flowmeter`, from your Azure Artifacts feed. This guide is tailored for the `flowmeter` package,
but the steps can be adapted for any private package hosted in Azure Artifacts.

## Background:

Azure Artifacts is a service in Azure DevOps that allows you to host and share private packages,
including Python packages (like the `flowmeter` package). Poetry is a dependency management tool
for Python that can work with private package feeds.

______________________________________________________________________

## 1. Retrieve the Azure Artifacts Feed URL

First, you'll need the URL for your Azure Artifacts feed where the `flowmeter` package is hosted.
In this case, the feed is named `slid`.

1. Navigate to your Azure DevOps project.

1. In the left-hand menu, click on **Artifacts**.

1. Select the feed where your package is located (in this case, **`slid`**).

1. Click the **"Connect to feed"** button.

1. In the pop-up, you can select "pip" to see the general feed URL. For `flowmeter` it looks like
   this:
   `https://pkgs.dev.azure.com/rosen-nxt/Slid/_packaging/slid/pypi/simple/`

   **Make a note of this URL.**

______________________________________________________________________

## 2. Configure Poetry to Find the Feed (Optional, for new packages)

If this is the first time you're installing a package from the `slid` Azure Artifacts feed within a
project, you'll need to tell Poetry where to look for it. If the feed is already configured in your
`pyproject.toml`, you can skip this step.

Open your terminal in the root of your Poetry project and run the following command:

```bash
poetry source add --priority=supplemental az_slid https://pkgs.dev.azure.com/rosen-nxt/Slid/_packaging/slid/pypi/simple/
```

- **`az_slid`**: This is the descriptive name for your feed that Poetry will use. The prefix
  `az_` is optional but can help distinguish it as an Azure feed.
- Replace the URL with the actual URL you obtained in step 1.
- `--priority=supplemental` is generally recommended. This tells Poetry to search standard PyPI
  indices first, and then your private feed if the package isn't found there.

This command will automatically add the feed configuration to your project's `pyproject.toml` file,
looking similar to this:

```toml
# pyproject.toml
[[tool.poetry.source]]
name = "az_slid"
url = "https://pkgs.dev.azure.com/rosen-nxt/Slid/_packaging/slid/pypi/simple/"
priority = "supplemental"
```

______________________________________________________________________

## 3. Set Up Authentication

Azure Artifacts requires authentication to download packages. Using a
**Personal Access Token (PAT)** is the most common and secure method.

### 3.1. Create a Personal Access Token (PAT)

1. In Azure DevOps, go to **User settings** (the gear icon in the top right corner) ->
   **Personal access tokens**.
1. Click **"New Token"**.
1. Provide a **name** for the token (e.g., "PoetrySlidAccess") and set an **expiration date**.
1. Under **"Scopes"**, select **"Packaging"** and grant at least **"Read"** permissions (or
   "Read & write" if you also plan to publish packages to this feed).
1. **Copy the generated PAT immediately.** It will not be displayed again after you leave this
   page.

### 3.2. Configure Poetry with the PAT

You should provide the PAT to Poetry via environment variables. This is the most secure method,
especially for CI/CD pipelines.

Open your terminal and set the following environment variables. Remember that **any hyphens (`-`)
in your feed name (e.g., `my-feed`) must be replaced with underscores (`_`) when using environment
variables**. Since for `flowmeter` it is `az_slid`, it has to be:

For Mac/Linux:

```bash
export POETRY_HTTP_BASIC_AZ_SLID_USERNAME="<any_string>"
export POETRY_HTTP_BASIC_AZ_SLID_PASSWORD="<your_pat>"
```

In Windows Powershell:

```powershell
$env:POETRY_HTTP_BASIC_AZ_SLID_USERNAME = "<any_string>"
$env:POETRY_HTTP_BASIC_AZ_SLID_PASSWORD = "<your_pat>"
```

In Windows CMD:

```cmd
set POETRY_HTTP_BASIC_AZ_SLID_USERNAME=your_username
set POETRY_HTTP_BASIC_AZ_SLID_PASSWORD=your_pat
```

- `<any_string>`: The username can be any non-empty string. Azure DevOps feeds use the PAT as the
  password, and the username is ignored but required.
- `<your_pat>`: This is the Personal Access Token you generated in the previous step.

Note that these environment variables are set for the duration of the terminal session only.
For persistent local development, you might add these `export` commands to your shell's profile
file (e.g., `.bashrc`, `.zshrc`). For CI/CD, configure these as secret variables in your pipeline
settings.
In Windows these have to be added to the system environment variables via the Windows System Properties dialog (requires Administrator rights).

______________________________________________________________________

## 4. Install Your Package

Once the `slid` feed is configured and authentication is set up, you can install your package like
any other dependency:

1. Add the package to your `pyproject.toml` or directly via the command line:

   ```bash
   poetry add flowmeter
   ```

   If your `flowmeter` package in `pyproject.toml` needs to explicitly specify the source (e.g.,
   if there's a name conflict with a PyPI package, and you used `--priority=explicit` for the `slid`
   source):

   ```toml
   # pyproject.toml
   [tool.poetry.dependencies]
   # ... other dependencies ...
   flowmeter = { version = "^1.0.0", source = "az_slid" } # Match 'source' to your feed name
   ```

1. Run `poetry install` if you manually added it to `pyproject.toml`, or `poetry add` will handle
   the installation for you.

Poetry should now be able to find and install `flowmeter` (or any other package) from your `slid`
Azure Artifacts feed.

## 5. Troubleshooting

- If you get a 401 Unauthorized error, double-check:
  - The environment variable names match your source name (`az_slid` → `AZ_SLID`).
  - The PAT has Packaging > Read scope.
  - You set the variables in the same terminal session as you run Poetry.
  - Try running `poetry install -vvv` for more detailed error output.
