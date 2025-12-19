# Installing Python Packages from Azure Artifacts with uv

This guide explains how to configure **uv** to install private Python packages, such as
`flowmeter`, from your Azure Artifacts feed. This guide is tailored for the `flowmeter` package,
but the steps can be adapted for any private package hosted in Azure Artifacts.

## Background

Azure Artifacts is a service in Azure DevOps that allows you to host and share private packages,
including Python packages (like the `flowmeter` package). **uv** is a dependency management tool
for Python that can work with private package feeds using standard configuration methods.

______________________________________________________________________

## 1. Retrieve the Azure Artifacts Feed URL

First, you'll need the URL for your Azure Artifacts feed where the `flowmeter` package is hosted.
In this case, the feed is named `slid`.

1. Navigate to your Azure DevOps project.

1. In the left-hand menu, click on **Artifacts**.

1. Select the feed where your package is located (in this case, **`slid`**).

1. Select the package you want to install (e.g., **`flowmeter`**).

1. Click the **"Connect to feed"** button.

1. In the pop-up, you can select "pip" to see the general feed URL. For `flowmeter` it looks like
   this:
   `https://pkgs.dev.azure.com/rosen-nxt/Slid/_packaging/slid/pypi/simple/`

   **Make a note of this URL.**

______________________________________________________________________

## 2. Configure uv to Find the Feed

To tell uv where to look for the private package, you need to add the feed configuration to your
`pyproject.toml`.

Open your `pyproject.toml` file and add the following section manually. We give the feed the name `az_slid`:

```toml
# pyproject.toml

[[tool.uv.index]]
name = "az_slid"
url = "https://pkgs.dev.azure.com/rosen-nxt/Slid/_packaging/slid/pypi/simple/"
# Optional: Set 'explicit = true' if you ONLY want to use this feed for specific packages
# explicit = true
```

- **name**: A descriptive name (az_slid) used to reference this feed in environment variables and pinning configurations.

- **url**: The URL you obtained in step 1.

______________________________________________________________________

## 3. Set Up Authentication

Azure Artifacts requires authentication to download packages. Using a
**Personal Access Token (PAT)** is the most common and secure method.

### 3.1. Create a Personal Access Token (PAT)

1. In Azure DevOps, go to **User settings** (the gear icon in the top right corner) ->
   **Personal access tokens**.
1. Click **"New Token"**.
1. Provide a **name** for the token (e.g., "UvSlidAccess") and set an **expiration date**.
1. Under **"Scopes"**, select **"Packaging"** and grant at least **"Read"** permissions (or
   "Read & write" if you also plan to publish packages to this feed).
1. **Copy the generated PAT immediately.** It will not be displayed again after you leave this
   page.

### 3.2. Configure uv with the PAT

You should provide the PAT to uv via environment variables. This is the most secure method,
especially for CI/CD pipelines.

Open your terminal and set the following environment variables. Remember that **any hyphens (`-`)
in your feed name (e.g., `my-feed`) must be replaced with underscores (`_`) when using environment
variables**. Since for `flowmeter` it is `az_slid`, uv expects `UV_INDEX_AZ_SLID_...`:

For Mac/Linux:

```bash
export UV_INDEX_AZ_SLID_USERNAME="unused"
export UV_INDEX_AZ_SLID_PASSWORD="<your_pat>"
```

For Windows PowerShell:

```powershell
$env:UV_INDEX_AZ_SLID_USERNAME="unused"
$env:UV_INDEX_AZ_SLID_PASSWORD="<your_pat>"
```

In Windows Command Prompt:

```cmd
set UV_INDEX_AZ_SLID_USERNAME=unused
set UV_INDEX_AZ_SLID_PASSWORD=<your_pat>
```

- `<any_string>`: The username can be any non-empty string. Azure DevOps feeds use the PAT as the
  password, and the username is ignored but required.
- `<your_pat>`: This is the Personal Access Token you generated in the previous step.

Note that these environment variables are set for the duration of the terminal session only.
For persistent local development, you might add these `export` commands to your shell's profile
file (e.g., `.bashrc`, `.zshrc`) or use a `.env` file. For CI/CD, configure these as secret variables in your pipeline
settings.
In Windows these have to be added to the system environment variables via the Windows System Properties dialog (requires Administrator rights).

## 4. Install Your Package

Once the `slid` feed is configured and authentication is set up, you can install your package like
any other dependency:

1. Add the package to your `pyproject.toml` or directly via the command line:

   ```bash
   uv add flowmeter
   ```

To prevent dependency confusion (where a public package with the same name might be installed instead), it is best practice to tell uv explicitly that flowmeter belongs to az_slid.
Add this to your pyproject.toml:

```toml
# pyproject.toml
[tool.uv.sources]
flowmeter = { index = "az_slid" } # Match 'index' to your feed name
```

1. Run `uv sync` to update the lockfile and environment.

uv should now be able to find and install `flowmeter` from your `az_slid` Azure Artifacts feed.

## 5. Troubleshooting

- If you get a 401 Unauthorized error, double-check:
  - The environment variable names match your source name (`az_slid` → `AZ_SLID`).
  - The PAT has Packaging > Read scope.
  - You set the variables in the same terminal session as you run uv (or checked your `.env` file).
  - Try running `uv add flowmeter -v` for more detailed error output.
