Default of Credit Card Clients — Statistical Analysis

This submission has two parts that must be kept together in the same folder and point at the same dataset/ file, so they always produce matching numbers:

File	Purpose
Default_of_Credit_Card_Clients_Analysis.ipynb	Main statistical analysis notebook: dataset exploration, descriptive statistics, probability, and inferential statistics (Sections 1–6 of the assignment).
app.py	Standalone interactive GUI (v2.0, Streamlit) — Data Explorer, Descriptive & Visuals, Probability Calculator, and Hypothesis Testing Lab tabs.
Why they match

Both files load the dataset with the same search order and the same column standardization (renaming default payment next month → default, etc.). As long as the dataset file sits in the same dataset/ folder next to both files, the notebook and the GUI will always agree.

Folder layout
project/
├── README.md
├── requirements.txt
├── dataset/
│   └── default of credit card clients.csv
├── Default_of_Credit_Card_Clients_Analysis.ipynb
└── app.py
Running the notebook

Open Default_of_Credit_Card_Clients_Analysis.ipynb in Jupyter and run all cells top to bottom.

Running the GUI
bash
pip install -r requirements.txt
streamlit run app.py

The app will automatically look for the dataset in dataset/; 
if it isn't found, you can upload it from the sidebar instead.