# Developer Environment Setup Guide

## Prerequisites

Before you begin, ensure that you have the following installed on your system:

- [Git](https://git-scm.com/book/en/v2/Getting-Started-Installing-Git)
- [Poetry](https://python-poetry.org/docs/#installation)

## Clone the Repository

```bash
git clone git@github.com:flowmeter-nxt/uspo-flow-analyzer.git
cd uspo-flow-analyzer
```

## Install dependencies

If you are working on a Linux or Windows system, run

```bash
make install
```

If you are working on MacOS, run:

```bash
make install_macos
```

instead. Unfortunately, you have to install a older pytorch version, 
because there is no Mac support provided by Pytorch.

## Run tests

Ensure everything is set up correctly by running the tests:

```bash
make test
```

If all tests pass, you're ready to start contributing to the project! 🎉
