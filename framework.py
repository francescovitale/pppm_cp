import os
import sys
import math
import time
import random
import warnings
from copy import deepcopy
from itertools import permutations
from statistics import mean
from collections import defaultdict, Counter
from math import sqrt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import func_timeout
import pm4py

from pm4py.objects.log.importer.xes import importer as xes_importer
from pm4py.objects.log.util import dataframe_utils
from pm4py.objects.log.obj import EventLog
from pm4py.objects.conversion.log import converter as log_converter
from pm4py.objects.petri_net.importer import importer as pnml_importer
from pm4py.objects.petri_net.exporter import exporter as pnml_exporter
from pm4py.algo.evaluation.replay_fitness import algorithm as replay_fitness
from pm4py.algo.conformance.alignments.petri_net import algorithm as alignments

warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

input_dir = "Input/"
input_training_dir = input_dir + "Training/"
input_validation_dir = input_dir + "Validation/"
input_test_dir = input_dir + "Test/"

output_dir = "Output/"
output_petrinets_dir = output_dir + "PetriNets/"
output_metrics_dir = output_dir + "Metrics/"

class FitnessClassifier:

	def __init__(self):
		self.fitness_means = None
		self.diseases = None

	def fit(self, df):
		if "Fitness" not in df.columns or "Disease" not in df.columns:
			raise ValueError("Input DataFrame must contain 'Fitness' and 'Disease' columns.")
		
		self.fitness_means = df.groupby("Disease")["Fitness"].mean().to_dict()
		self.diseases = list(self.fitness_means.keys())

	def predict(self, df):
		if self.fitness_means is None:
			raise ValueError("Classifier has not been fitted yet.")

		if "Fitness" not in df.columns:
			raise ValueError("Input DataFrame must contain 'Fitness' column.")
		
		predictions = []
		
		min_disease = min(self.fitness_means, key=self.fitness_means.get)

		predictions = [min_disease] * len(df)

		return np.array(predictions)

	def evaluate(self, df):
		y_true = df["Disease"]
		y_pred = self.predict(df)

		acc = accuracy_score(y_true, y_pred)
		precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
		cm = confusion_matrix(y_true, y_pred, labels=sorted(y_true.unique()))

		metrics = {
			"accuracy": acc,
			"precision_macro": precision,
			"recall_macro": recall,
			"f1_macro": f1,
			"confusion_matrix": cm
		}

		return metrics, y_true, y_pred

def load_data():
	def load_split(split_dir):
		split_logs = {}
		for filename in os.listdir(split_dir):
			if not filename.endswith(".xes"):
				continue
			dataset_name = filename.replace("L_", "").replace(".xes", "")
			filepath = os.path.join(split_dir, filename)
			split_logs[dataset_name] = xes_importer.apply(filepath)
		return split_logs

	training_logs = load_split(input_training_dir)
	validation_logs = load_split(input_validation_dir)
	test_logs = load_split(input_test_dir)

	return training_logs, validation_logs, test_logs

def process_discovery(training_logs, variant, noise_threshold):
	petri_nets = {}
	for disease_type in training_logs:
		petri_nets[disease_type] = {}
		if variant == "im":
			petri_nets[disease_type]["network"], petri_nets[disease_type]["initial_marking"], petri_nets[disease_type]["final_marking"] = pm4py.discover_petri_net_inductive(
				training_logs[disease_type], noise_threshold=noise_threshold)
		
		elif variant.lower() == "ilp":
			petri_nets[disease_type]["network"], petri_nets[disease_type]["initial_marking"], petri_nets[disease_type]["final_marking"] = pm4py.discover_petri_net_ilp(
				training_logs[disease_type], alpha=1-noise_threshold)
	
		elif variant.lower() == "hm":
			petri_nets[disease_type]["network"], petri_nets[disease_type]["initial_marking"], petri_nets[disease_type]["final_marking"] = pm4py.discover_petri_net_heuristics(
				training_logs[disease_type], dependency_threshold=noise_threshold)
				
	return petri_nets
	
	
def anonymize_logs(logs, epsilon_value):
	anonymized_logs = {}

	for disease_type, log in logs.items():
		if log is None or len(log) == 0:
			continue

		traces = list(log)
		trace_lengths = [len(t) for t in traces]

		if not trace_lengths:
			continue

		epsilon = epsilon_value

		k = int(np.percentile(trace_lengths, 80))
		k = max(1, min(k, 8))

		variants = Counter(tuple(e["concept:name"] for e in trace) for trace in traces)
		max_variant_freq = max(variants.values())
		p = min(3, max_variant_freq)
		p = max(1, p)


		try:
			anonymized_log = pm4py.anonymize_differential_privacy(
				log,
				epsilon=epsilon,
				k=k,
				p=p
			)
		except Exception:
			anonymized_log = pm4py.anonymize_differential_privacy(
				log,
				epsilon=1.0,
				k=1,
				p=1
			)

		anonymized_logs[disease_type] = pm4py.convert_to_event_log(anonymized_log)

	return anonymized_logs

def compute_diagnoses(petri_net, event_log):
	import pandas as pd
	from pm4py.objects.log.obj import EventLog

	event_log_activities = set(get_event_log_activities(event_log))
	final_rows = []

	for trace_idx, trace in enumerate(event_log):
		petri_net_activities = set(get_petri_net_activities(petri_net))
		all_activities = sorted(list(petri_net_activities.union(event_log_activities)))
		log = EventLog([trace])

		try:
			trace_diagnoses = generate_ab_diagnoses(log, petri_net, all_activities)
		except:
			final_rows.append(None)
			continue

		final_rows.append(trace_diagnoses)

	final_df = pd.DataFrame(final_rows)
	return final_df

def get_event_log_activities(event_log):
	activities = []
	for trace in event_log:
		for event in trace:
			if event["concept:name"] not in activities:
				activities.append(event["concept:name"])
	return list(set(activities))

def get_petri_net_activities(petri_net):
	activities = []
	transitions = list(petri_net["network"]._PetriNet__get_transitions())
	for transition in transitions:
		label = transition._Transition__get_label()
		if label is not None:
			activities.append(label)
	return activities

def generate_ab_diagnoses(log, petri_net, activities):
	ab_diagnoses = {activity: 0 for activity in activities}
	fitness, aligned_traces = compute_fitness(petri_net, log)
	temp = [list(at.values())[0] for at in aligned_traces]
	aligned_traces = temp
	misaligned_activities = compute_misaligned_activities(log, aligned_traces)
	for misaligned_activity, count in misaligned_activities.items():
		ab_diagnoses[misaligned_activity] = count
	ab_diagnoses["Fitness"] = fitness
	return ab_diagnoses

def compute_fitness(petri_net, event_log):
	parameters = {log_converter.Variants.TO_EVENT_LOG.value.Parameters.CASE_ID_KEY: 'CaseID'}
	aligned_traces = alignments.apply_log(event_log, petri_net["network"], petri_net["initial_marking"], petri_net["final_marking"], parameters=parameters, variant=alignments.Variants.VERSION_STATE_EQUATION_A_STAR)
	log_fitness = replay_fitness.evaluate(aligned_traces, variant=replay_fitness.Variants.ALIGNMENT_BASED)["log_fitness"]
	return log_fitness, aligned_traces

def compute_misaligned_activities(event_log, aligned_traces):
	misaligned_activities = {}
	events = {}
	for aligned_trace in aligned_traces:
		for move in aligned_trace:
			log_behavior, model_behavior = move[0], move[1]
			if log_behavior != model_behavior:
				if log_behavior not in [None, ">>"]:
					events[log_behavior] = events.get(log_behavior, 0) + 1
				elif model_behavior not in [None, ">>"]:
					events[model_behavior] = events.get(model_behavior, 0) + 1
	while events:
		popped_event = events.popitem()
		if popped_event[1] > 0:
			misaligned_activities[popped_event[0]] = popped_event[1]
	return misaligned_activities

def aggregate_diagnoses(anonymized_logs, petri_nets):
	all_diagnoses = []
	for disease, log in anonymized_logs.items():
		if log is None or len(log) == 0:
			continue
		diagnoses_df = compute_diagnoses(petri_nets[disease], log)
		diagnoses_df["Disease"] = disease
		all_diagnoses.append(diagnoses_df)

	if not all_diagnoses:
		return pd.DataFrame()

	final_df = pd.concat(all_diagnoses, ignore_index=True)
	final_df = final_df.fillna(0)
	cols = [c for c in final_df.columns if c not in ["Fitness", "Disease"]]
	final_df = final_df[cols + ["Fitness", "Disease"]]
	return final_df

def train_classifier(df, classifier_type, include_fitness):
	from sklearn.preprocessing import LabelEncoder
	drop_cols = ["Disease"]
	if not include_fitness:
		drop_cols.append("Fitness")
	X_train = df.drop(columns=drop_cols)
	y_train = df["Disease"]
	le = LabelEncoder()
	y_encoded = le.fit_transform(y_train)

	classifier_type = classifier_type.lower()
	if classifier_type == "xgboost":
		classifier = XGBClassifier(objective='multi:softprob', eval_metric='mlogloss', n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
	elif classifier_type == "random_forest":
		classifier = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
	elif classifier_type == "logistic":
		classifier = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000, random_state=42)
	else:
		raise ValueError(f"Unsupported classifier_type: {classifier_type}")

	classifier.fit(X_train, y_encoded)
	return classifier, X_train, y_train, le

def classify_and_evaluate(classifier, diagnoses_df, X_train_columns, include_fitness, le=None):
	X_test = diagnoses_df.drop(columns=["Disease"])
	if not include_fitness and "Fitness" in X_test.columns:
		X_test = X_test.drop(columns=["Fitness"])
	X_test_aligned = X_test.reindex(columns=X_train_columns, fill_value=0)

	y_true = diagnoses_df["Disease"]
	if le is not None:
		y_pred_encoded = classifier.predict(X_test_aligned)
		y_pred = le.inverse_transform(y_pred_encoded)
	else:
		y_pred = classifier.predict(X_test_aligned)

	acc = accuracy_score(y_true, y_pred)
	precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
	cm = confusion_matrix(y_true, y_pred, labels=sorted(y_true.unique()))

	metrics = {"accuracy": acc, "precision_macro": precision, "recall_macro": recall, "f1_macro": f1, "confusion_matrix": cm}
	return metrics, y_true, y_pred

def run_repeated_classification(
    validation_diagnoses,
    anonymized_validation_diagnoses,
    anonymized_test_diagnoses,
    classifier_type,
    n_runs=5
):
    import numpy as np
    import os

    privacy_metrics_list = []
    non_privacy_metrics_list = []
    fitness_metrics_list = []

    for _ in range(n_runs):
        clf_pa, X_train_pa, _, le_pa = train_classifier(
            anonymized_validation_diagnoses,
            classifier_type,
            include_fitness=True
        )
        metrics_pa, _, _ = classify_and_evaluate(
            clf_pa,
            anonymized_test_diagnoses,
            X_train_pa.columns,
            include_fitness=True,
            le=le_pa
        )
        privacy_metrics_list.append(metrics_pa)

        clf_npa, X_train_npa, _, le_npa = train_classifier(
            validation_diagnoses,
            classifier_type,
            include_fitness=True
        )
        metrics_npa, _, _ = classify_and_evaluate(
            clf_npa,
            anonymized_test_diagnoses,
            X_train_npa.columns,
            include_fitness=True,
            le=le_npa
        )
        non_privacy_metrics_list.append(metrics_npa)

        fitness_clf = FitnessClassifier()
        fitness_clf.fit(validation_diagnoses)
        metrics_fitness, _, _ = fitness_clf.evaluate(anonymized_test_diagnoses)
        fitness_metrics_list.append(metrics_fitness)

    def mean_metrics(metrics_list):
        mean_dict = {}
        keys = [k for k in metrics_list[0].keys() if k != "confusion_matrix"]
        for k in keys:
            mean_dict[k] = np.mean([m[k] for m in metrics_list])
        cm_list = [m["confusion_matrix"] for m in metrics_list]
        mean_dict["confusion_matrix"] = np.round(np.mean(cm_list, axis=0))
        return mean_dict

    privacy_mean = mean_metrics(privacy_metrics_list)
    non_privacy_mean = mean_metrics(non_privacy_metrics_list)
    fitness_mean = mean_metrics(fitness_metrics_list)

    save_all_metrics(privacy_mean, non_privacy_mean, fitness_mean, classifier_type)

    def print_metrics(classifier_name, metrics, class_labels=None):
        print(f"\n=== {classifier_name} ===")
        print(f"Accuracy:           {metrics['accuracy']:.4f}")
        print(f"Precision (macro):  {metrics['precision_macro']:.4f}")
        print(f"Recall (macro):     {metrics['recall_macro']:.4f}")
        print(f"F1-score (macro):   {metrics['f1_macro']:.4f}")

        if "confusion_matrix" in metrics:
            print("\nConfusion Matrix:")
            cm = metrics["confusion_matrix"]
            if class_labels is None:
                class_labels = [f"C{i}" for i in range(cm.shape[0])]
            header = "      " + " ".join([f"{lbl:>5}" for lbl in class_labels])
            print(header)
            for i, row in enumerate(cm):
                row_str = " ".join([f"{int(v):>5}" for v in row])
                print(f"{class_labels[i]:>5} {row_str}")

    class_labels = sorted(anonymized_test_diagnoses["Disease"].unique())
    print_metrics(f"{classifier_type} privacy-aware mean metrics", privacy_mean, class_labels)
    print_metrics(f"{classifier_type} non-privacy-aware mean metrics", non_privacy_mean, class_labels)
    print_metrics("Fitness-only classifier mean metrics", fitness_mean, class_labels)



def save_petri_nets(petri_nets):

	for disease_type, net_info in petri_nets.items():
		if net_info and "network" in net_info:
			net = net_info["network"]
			initial_marking = net_info["initial_marking"]
			final_marking = net_info["final_marking"]
			pnml_file = os.path.join(output_petrinets_dir, f"{disease_type}.pnml")
			pnml_exporter.apply(net, initial_marking, pnml_file, final_marking=final_marking)
			print(f"Saved Petri net for {disease_type} to {pnml_file}")

def save_all_metrics(privacy_mean, non_privacy_mean, fitness_mean, classifier_type):
    import os
    import pandas as pd

    global output_metrics_dir
    os.makedirs(output_metrics_dir, exist_ok=True)

    privacy = privacy_mean.copy()
    privacy.pop("confusion_matrix", None)
    non_privacy = non_privacy_mean.copy()
    non_privacy.pop("confusion_matrix", None)
    fitness = fitness_mean.copy()
    fitness.pop("confusion_matrix", None)

    privacy["Classifier"] = f"{classifier_type} Privacy-Aware"
    non_privacy["Classifier"] = f"{classifier_type} Non-Privacy-Aware"
    fitness["Classifier"] = "Fitness-Only"

    df = pd.DataFrame([privacy, non_privacy, fitness])

    csv_path = os.path.join(output_metrics_dir, f"{classifier_type}.csv")
    df.to_csv(csv_path, index=False)

    txt_path = os.path.join(output_metrics_dir, f"{classifier_type}.txt")
    with open(txt_path, "w") as f:
        for _, row in df.iterrows():
            f.write(f"=== {row['Classifier']} ===\n")
            for col in df.columns:
                if col != "Classifier":
                    f.write(f"{col}: {row[col]:.4f}\n")
            f.write("\n")

    print(f"Metrics saved to:\n  CSV: {csv_path}\n  TXT: {txt_path}")


try:
	variant = sys.argv[1]
	noise_threshold = float(sys.argv[2])
	classifier_type = sys.argv[3]
	epsilon_value = float(sys.argv[4])
except IndexError:
	print("Enter the right number of input arguments.")
	sys.exit()

training_logs, validation_logs, test_logs = load_data()
petri_nets = process_discovery(training_logs, variant, noise_threshold)
save_petri_nets(petri_nets)
anonymized_validation_logs = anonymize_logs(validation_logs, epsilon_value)
anonymized_test_logs = anonymize_logs(test_logs, epsilon_value)

validation_diagnoses = aggregate_diagnoses(validation_logs, petri_nets)
anonymized_validation_diagnoses = aggregate_diagnoses(anonymized_validation_logs, petri_nets)
anonymized_test_diagnoses = aggregate_diagnoses(anonymized_test_logs, petri_nets)

run_repeated_classification(
	validation_diagnoses,
	anonymized_validation_diagnoses,
	anonymized_test_diagnoses,
	classifier_type,
	n_runs=20
)