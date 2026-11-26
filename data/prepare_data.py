from datasets import load_dataset

# Load English-German dataset
dataset = load_dataset("bentrevett/multi30k")

# Display dataset information
print(dataset)

# Extract training data
train_data = dataset["train"]

# Extract validation data
valid_data = dataset["validation"]

# Extract testing data
test_data = dataset["test"]

# Display dataset sizes
print("Training samples:", len(train_data))
print("Validation samples:", len(valid_data))
print("Testing samples:", len(test_data))

# Display one English-German sentence pair
sample = train_data[0]

print("\nEnglish:", sample["en"])
print("German:", sample["de"])