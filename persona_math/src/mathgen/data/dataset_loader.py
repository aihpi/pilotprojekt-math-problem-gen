import torch
from transformers import pipeline
from datasets import load_dataset, DatasetDict
from langdetect import detect
import random
import json
import os
import pandas as pd
from pprint import pformat

class Dataset:
    """
    A class to represent and manipulate a dataset for zero-shot classification.

    Attributes
    ----------
    MODEL_NAME : str
        The name of the model to be used for classification.
    DATASET_NAME : str
        The name of the dataset to be loaded.
    DATASET_SUBSET : str
        The subset of the dataset to be loaded.
    DEFAULT_SAMPLE_SIZE : int
        The default number of samples to be selected from the dataset.
    DEVICE : int
        The device to be used for computation (GPU if available).
    """

    MODEL_NAME = "facebook/bart-large-mnli"
    DATASET_NAME = "proj-persona/PersonaHub"
    DATASET_SUBSET = "persona"
    DEVICE = 0 if torch.cuda.is_available() else -1

    def __init__(self, file_path : str, sample_size : int = 2000):
        """
        Initialize the Dataset instance with a sample size and optionally load data from a file.

        Parameters
        ----------
        file_path : str
            The file path to load the dataset from.
        sample_size : int, optional
            The number of samples to be selected from the dataset.
        """
        self.sample_size = sample_size
        self._cached_data = None

        if os.path.exists(file_path):
            print(f"File: {file_path} exists")
            self.load_data(file_path)
        else:
            print(f"File: {file_path} doesn't exist")
            self.classify_data()
            self.save_data(file_path)

    def get_sentence(self, category: str = "School Friendly", subcategory: str = None) -> str:
        """
        Get a random or specified sentence from the organized dataset.

        Parameters
        ----------
        category : str, optional
            The main category to retrieve a sentence from.
        subcategory : str, optional
            The subcategory to retrieve a sentence from.

        Returns
        -------
        str
            A random or specified sentence from the organized dataset.

        Raises
        ------
        ValueError
            If the specified category or subcategory is not found.
        """
        organized_data = self.classify_data()
        
        if category not in organized_data:
            raise ValueError(f"Category '{category}' not found in the organized data.")
        
        if subcategory:
            if subcategory not in organized_data[category]:
                raise ValueError(f"Subcategory '{subcategory}' not found in category '{category}'.")
            sentences = organized_data[category][subcategory]
        else:
            sentences = [sentence for subcategory_sentences in organized_data[category].values() for sentence in subcategory_sentences]
        
        if not sentences:
            raise ValueError("No sentences found for the specified category/subcategory.")
        
        return random.choice(sentences)
    
    def get_total_length(self) -> int:
        """
        Calculate the total number of sentences in all subcategories.

        Returns
        -------
        int
            The total number of sentences in the dataset.
        """
        organized_data = self.classify_data()
        total_length = sum(len(subcategory_sentences) for subcategory_sentences in organized_data["School Friendly"].values())
        return total_length
    
    def get_data_summary(self) -> str:
        """
        Provide a summary of the dataset, including the number of sentences in each subcategory within 'School Friendly'.

        Returns
        -------
        str
            A summary of the dataset.
        """
        organized_data = self.classify_data()
        summary = "Data Summary:\n"
        for subcategory, sentences in organized_data["School Friendly"].items():
            summary += f"{subcategory}: {len(sentences)} sentences\n"
        return summary
    
    def save_data(self, file_path: str):
        """
        Save the 'School Friendly' data to a JSON file.

        Parameters
        ----------
        file_path : str
            The file path where the data should be saved.
        """
        organized_data = self.classify_data()
        school_friendly_data = organized_data.get("School Friendly", {})
        
        with open(file_path, 'w') as file:
            json.dump(school_friendly_data, file)

    def load_data(self, file_path: str):
        """
        Load 'School Friendly' data from a JSON file into the cache.

        Parameters
        ----------
        file_path : str
            The file path from where the data should be loaded.
        """
        with open(file_path, 'r') as file:
            school_friendly_data = json.load(file)
        
        self._cached_data = {"School Friendly": school_friendly_data}


    def classify_data(self) -> dict:
        """
        Classify the dataset and organize sentences into categories.

        Returns
        -------
        dict
            A dictionary of organized sentences by categories.
        """
        if self._cached_data is not None:
            return self._cached_data
        
        categories = self._define_categories()
        all_labels = [label for sublist in categories.values() for label in sublist]
        data = self._load_and_preprocess_dataset(Dataset.DATASET_NAME, Dataset.DATASET_SUBSET, self.sample_size)
        
        classifier = pipeline("zero-shot-classification", model=Dataset.MODEL_NAME, device=Dataset.DEVICE)
        
        classified_data = data['train'].map(lambda batch: self._classify_batch(batch, classifier, all_labels), batched=True, batch_size=500)
        organized_data = self._organize_classified_sentences(classified_data, categories)
        
        self._cached_data = organized_data
        return organized_data
    

    @staticmethod
    def _define_categories() -> dict:
        """
        Define and return the main categories and subcategories.

        Returns
        -------
        dict
            A dictionary of main categories and their subcategories.
        """
        return {
            "School Friendly": ["School friendly", "Educational", "Scientific", "Historical", "Cultural", "Health and Wellness", "Environmental", "Positive", "Inspirational", "Safety", "Sports and Recreation"],
            "Not School Friendly": ["Political", "War", "Sexual", "Conspiracy", "Violent", "Hate Speech", "Drug-related", "Profanity", "Sensitive Topics", "Bullying", "Illegal Activities", "Religious"]
        }

    @staticmethod
    def _load_and_preprocess_dataset(dataset_name: str, dataset_subset: str, sample_size: int) -> DatasetDict:
        """
        Load and preprocess the dataset by filtering and selecting samples.

        Parameters
        ----------
        dataset_name : str
            The name of the dataset to be loaded.
        dataset_subset : str
            The subset of the dataset to be loaded.
        sample_size : int
            The number of samples to be selected from the dataset.

        Returns
        -------
        DatasetDict
            The preprocessed dataset.
        """
        data = load_dataset(dataset_name, dataset_subset)
        data_small = data['train'].select(range(sample_size))
        data_small_filtered = data_small.map(Dataset._filter_language, batched=True, batch_size=500)
        return DatasetDict({'train': data_small_filtered})

    @staticmethod
    def _filter_language(batch: dict) -> dict:
        """
        Filter out non-English and non-German sentences.

        Parameters
        ----------
        batch : dict
            A batch of sentences.

        Returns
        -------
        dict
            A dictionary with filtered sentences.
        """
        filtered_persona = [text for text in batch["persona"] if detect(text) in ["en", "de"]]
        return {"persona": filtered_persona}
    
    @staticmethod
    def _classify_batch(batch: dict, classifier, all_labels: list) -> dict:
        """
        Classify a batch of sentences.

        Parameters
        ----------
        batch : dict
            A batch of sentences.
        classifier : pipeline
            The zero-shot classification pipeline.
        all_labels : list
            A list of all labels to classify the sentences.

        Returns
        -------
        dict
            A dictionary with the top label for each sentence.
        """
        results = classifier(batch["persona"], all_labels)
        top_labels = [result["labels"][0] for result in results]
        return {"label": top_labels}

    @staticmethod
    def _organize_classified_sentences(classified_data: dict, categories: dict) -> dict:
        """
        Organize classified sentences into a dictionary of categories, focusing only on 'School Friendly' data.

        Parameters
        ----------
        classified_data : dict
            The classified dataset.
        categories : dict
            A dictionary of main categories and their subcategories.

        Returns
        -------
        dict
            A dictionary of organized 'School Friendly' sentences by subcategories.
        """
        school_friendly_sentences = {subcategory: [] for subcategory in categories["School Friendly"]}
        
        for sentence, label in zip(classified_data["persona"], classified_data["label"]):
            if label in school_friendly_sentences:
                school_friendly_sentences[label].append(sentence)
        
        return {"School Friendly": school_friendly_sentences}

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert the cached 'School Friendly' data to a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the 'School Friendly' data.
        """
        organized_data = self.classify_data()
        data = []
        for subcategory, sentences in organized_data["School Friendly"].items():
            for sentence in sentences:
                data.append({"Subcategory": subcategory, "Sentence": sentence})
        return pd.DataFrame(data)

    def __len__(self) -> int:
        """
        Return the total number of sentences in the dataset.

        Returns
        -------
        int
            The total number of sentences in the dataset.
        """
        return self.get_total_length()

    def __repr__(self) -> str:
        """
        Return a string representation of the dataset object.

        Returns
        -------
        str
            A string representation of the dataset object.
        """
        return f"Dataset({pformat(self._cached_data)})"

    def __str__(self) -> str:
        """
        Return a string representation of the dataset object.

        Returns
        -------
        str
            A string representation of the dataset object.
        """
        return self.get_data_summary()
