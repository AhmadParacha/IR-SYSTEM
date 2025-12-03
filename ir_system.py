import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import time



import os

# --- Configuration ---
DATA_FILE = 'Articles.csv'
TOP_K = 5 # Number of top results to return

def load_data(file_path):
    """
    Loads the articles dataset from a CSV file.
    Assumes the main text content is in a column named 'Article'.
    Implements encoding fallback to handle non-UTF-8 characters.
    """
    print(f"--- 1. Loading data from {file_path} ---")
    
    # Try common encodings in order
    encodings = ['utf-8', 'latin-1', 'cp1252']
    df = None
    
    for encoding in encodings:
        try:
            print(f"Attempting to read with encoding: {encoding}...")
            # Use 'on_bad_lines' (or 'error_bad_lines' in older versions) to handle malformed lines
            df = pd.read_csv(file_path, encoding=encoding, on_bad_lines='skip')
            print(f"Successfully loaded data using {encoding} encoding.")
            break # Exit loop if successful
        except UnicodeDecodeError as e:
            print(f"Decoding failed with {encoding}: {e}")
            continue # Try next encoding
        except FileNotFoundError:
            print(f"Error: The file '{file_path}' was not found.")
            return None
        except Exception as e:
            print(f"An unexpected error occurred during file loading: {e}")
            return None

    if df is None:
        print("\nError: Could not load the CSV file with common encodings. Please check the file format.")
        return None
        
    # Standard cleanup after successful load
    df.dropna(subset=['Article'], inplace=True)
    print(f"Loaded {len(df)} documents.")
    return df

def build_index(documents):
    """
    Builds the TF-IDF index (Vector Space Model).
    This handles tokenization, normalization, and inverse document frequency weighting.
    """
    print("--- 2. Building TF-IDF Index ---")
    # TfidfVectorizer handles:
    # 1. Tokenization (splitting text into words)
    # 2. Stop word removal (removing common words like 'the', 'a', 'is')
    # 3. TF-IDF calculation
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    
    # Fit the model to the documents and transform them into a matrix
    tfidf_matrix = vectorizer.fit_transform(documents)
    
    print(f"Index built. Matrix shape: {tfidf_matrix.shape}")
    # [Image of TF-IDF formula]
    return vectorizer, tfidf_matrix

def search_system(query, df, vectorizer, tfidf_matrix, k=TOP_K):
    """
    Performs the retrieval using Cosine Similarity.
    """
    if not query.strip():
        return [], 0.0 # Return empty results for empty query

    start_time = time.time()
    
    # 1. Transform the query into the same vector space
    query_vector = vectorizer.transform([query])
    
    # 2. Calculate Cosine Similarity between the query vector and all document vectors
    cosine_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    
    # 3. Get the indices of the top K highest scores
    top_k_indices = np.argsort(cosine_scores)[::-1][:k]
    
    retrieved_results = []
    
    for i in top_k_indices:
        if cosine_scores[i] > 0:
            retrieved_results.append({
                'rank': len(retrieved_results) + 1,
                'score': f"{cosine_scores[i]:.4f}",
                'heading': df.iloc[i]['Heading'],
                'article_snippet': df.iloc[i]['Article'][:150] + '...' # Show first 150 chars
            })

    end_time = time.time()
    query_speed = (end_time - start_time) * 1000 # Convert to ms
    
    return retrieved_results, query_speed

def main():
    """
    Main execution function for the IR system.
    """
    
    df = load_data(DATA_FILE)
    if df is None:
        print("\nExiting. Please ensure Articles.csv is in the correct directory.")
        return
        
    documents = df['Article'].tolist()
    

    vectorizer, tfidf_matrix = build_index(documents)

    print("\n--- 3. Interactive Search ---")
    print(f"You can now search the {len(documents)} articles. Type 'exit' or 'quit' to stop.")

    while True:
        try:
            user_query = input("\nEnter Query: ").strip()
            
            if user_query.lower() in ['exit', 'quit']:
                print("Exiting search system. Thanks for using IR SYSTEM. Goodbye!")
                break
            
            if not user_query:
                continue

            results, speed = search_system(user_query, df, vectorizer, tfidf_matrix)
            
            print(f"\nRetrieved {len(results)} results in {speed:.2f} ms:")
            
            if not results:
                print("No relevant articles found.")
            else:
                for result in results:
                    print("-" * 40)
                    print(f"Rank: {result['rank']} | Score: {result['score']}")
                    print(f"Headline: {result['heading']}")
                    print(f"Snippet: {result['article_snippet']}")
                print("-" * 40)
            
        except Exception as e:
            print(f"\nAn error occurred during the search loop: {e}")
            break

if __name__ == "__main__":
    main()