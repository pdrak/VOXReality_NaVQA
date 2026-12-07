import os
import re
from tqdm import tqdm

def extract_unique_words(folder_path):
    unique_words = set()
    word_pattern = re.compile(r'\b\w+\b')

    # Words to explicitly exclude
    excluded_words = {'n', 'q', 'nby', 'ncontinue', 'ncontinuing', 'nfollow', 'nfollowing', 'nnow', 'nthese', 'nthis', 'nturn', 'nyou'}
    
    # Words to explicitly include
    additional_words = {'continuing', 'i', 'am', 'so', 'sorry', 'not', 'sure'}

    # Get all .txt files in the folder
    txt_files = [f for f in os.listdir(folder_path) if f.endswith('.txt')]

    for filename in tqdm(txt_files, desc="Processing files"):
        file_path = os.path.join(folder_path, filename)
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read().lower()

            # Remove punctuation and special characters
            clean_text = re.sub(r'[^\w\s]', ' ', text)
            clean_text = clean_text.replace('\n', ' ')
            clean_text = re.sub(r'\s+', ' ', clean_text)

            words = word_pattern.findall(clean_text)

            # Exclude specific unwanted words
            filtered_words = [word for word in words if word not in excluded_words]

            unique_words.update(filtered_words)

    # Add additional required words
    unique_words.update(additional_words)

    return unique_words

folder = "D:\\Datasets\\Kontopoulos_new\\raw"
unique_words = extract_unique_words(folder)

print(f"Found {len(unique_words)} unique words:")
print(sorted(unique_words))

# Save vocabulary to a txt file
with open('vocabulary.txt', 'w', encoding='utf-8') as out_file:
    for word in sorted(unique_words):
        out_file.write(word + '\n')
print("📄 Vocabulary saved to 'vocabulary.txt'")