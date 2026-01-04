# Requirements to run the method

## Packages
This project has been executed on a Windows 11 machine with Python 3.11.5. A few libraries have been used within Python modules. Among these, there are:

- pm4py 2.7.11.11
- scipy 1.11.2
- scikit-learn 1.3.0
- xgboost 2.1.1

Please note that the list above is not comprehensive and there could be other requirements for running the project.

## Data
The data used in this implementation comes from the COVID-19 Synthea dataset, available at https://synthea.mitre.org/downloads.

# Execution instructions and project description

To run the experiment, it is sufficient to execute the framework.bat script. This script includes experimental parameters to set:

- The number of repetitions of the experiment (n_reps)
- The process discovery variants to use (pd_variant)
- The noise threshold of the process discovery variant (variant_threshold)
- The epsilon values for different privacy guarantees (epsilon_values)
- The machine learning classifier (classifier_type)

The script organizes the environment and executes the framework.py script, which performs the training part of the framework by building the privacy-aware classifier with the training traces and anonymized validation traces, and classifying the test traces with the classifier. The framework also includes the non-privacy-aware classifier to compare its performance with our proposal. The results are stored in the Results folder.
