# Hybrid Spam Filter

This project combines a multilayer perceptron (MLP) with fuzzy logic to detect email spam. The MLP analyzes the message text, and the fuzzy system uses its output to assess how likely the message is to be spam.

## Dataset

The project uses Enron-Spam, a collection of 33,716 labeled emails with separate subject and message fields. Download [Enron Spam Data from Kaggle](https://www.kaggle.com/datasets/marcelwiechmann/enron-spam-data) and extract the CSV to `data/raw/enron_spam_data.csv`.

The [dataset inspection notebook](src/inspect_data.ipynb) checks missing values, duplicates, and the distribution of spam and ham.