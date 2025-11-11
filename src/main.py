import os
import sys
# Add the src directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from taxi_analysis import TaxiClustering

def main():
    # Define the path to your CSV file
    data_path = os.path.join('data', 'yellow_tripdata_2015-01.csv')
    
    # Check if file exists
    if not os.path.exists(data_path):
        print(f"Error: CSV file not found at {data_path}")
        print("Please make sure your CSV file is in the 'data' folder")
        return
    
    # Initialize and run the analysis
    print("Starting NYC Taxi Clustering Analysis...")
    taxi_analysis = TaxiClustering(data_path)
    
    # Load data
    if not taxi_analysis.load_data():
        return
    
    # Preprocess data
    if not taxi_analysis.preprocess_data():
        return
    
    # Find optimal number of clusters
    optimal_k, wcss, silhouette_scores = taxi_analysis.find_optimal_k(max_k=8)
    
    # Perform clustering with optimal k
    silhouette_score = taxi_analysis.perform_kmeans(n_clusters=optimal_k)
    
    # Perform t-SNE visualization
    taxi_analysis.perform_tsne()
    
    # Create visualizations
    taxi_analysis.visualize_clusters()
    
    # Analyze cluster characteristics
    taxi_analysis.analyze_cluster_characteristics()
    
    print("Analysis completed successfully!")

if __name__ == "__main__":
    main()