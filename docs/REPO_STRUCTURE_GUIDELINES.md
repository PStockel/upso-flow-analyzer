# Repository Structure Guidelines

## Overview

This section outlines the structure of our repository. Following this structure will help us maintain an organized and efficient workflow, making it easier to locate and manage different components of the project.
Please make sure to follow the guidelines and locate new code into the best location.

## Directory Structure

### data

This directory can be used to store your test data, if you work locally with this repository.
Contents of this directory are excluded from git and will not be published in the repository.

### docs

This directory contains documentation related to the project. It should include user guides, design documents, and any other relevant documentation.

Please make sure to use markdown to write documentation.

### flowanalyzer

This directory contains the main package of the project. It is organized into subdirectories based on different stages of the project workflow.
All code should be stored inside this folder.

#### analysis

This subdirectory contains scripts and modules for data analysis. It should include exploratory data analysis (EDA), statistical analysis, benchmarking and any other analysis-related code.

#### preprocessing

This subdirectory contains scripts and modules for data preprocessing before fingerprint creation or training. It should include data cleaning, normalization and any other preprocessing-related code.

#### ffp_autocalibration

This subdirectory contains scripts and modules for flow fingerprint creation and autocalibration. It should include embedding creation and other fingerprint specific code.

#### postprocessing

This subdirectory contains scripts and modules for data postprocessing. It should include tasks such as result interpretation, model evaluation, and any other postprocessing-related code.

#### training

This subdirectory contains scripts and modules for model training. It should include code for training machine learning models or algorithms, hyperparameter tuning, and any other training-related code.

#### visualization

This subdirectory contains scripts and modules for data visualization. It should include code for creating plots, charts, and any other visualization-related code. Functions from this repository may be used for result analysis.

### sandbox

This directory contains experimental code and jupyter notebooks to play around and try new approaches. It is organized into subdirectories based on different customers or projects. Add new customers and projects if needed.

**Please make sure to move as many code as possible from this part of the repository to the `flowanalyzer` package to make your work available for others and prevent code duplication.**

#### continental

This subdirectory contains experimental code and jupyter notebooks related to Continental data.

#### diamondback

This subdirectory contains experimental code and jupyter notebooks related to Diamond Back data.

### tests

This directory contains test scripts and modules. It should include unit tests, integration tests, and any other test-related code to ensure the quality and correctness of the project.

If you implement a new function, make sure to write a unit test using pytest for this function, to test that it is working correctly. Implementing and running these tests regularly helps us keeping our code maintainable and stable.

## Conclusion

Following this repository structure will help us maintain an organized and efficient workflow, making it easier to locate and manage different components of the project. Happy coding! 🚀✨
