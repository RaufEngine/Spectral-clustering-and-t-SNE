import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class TaxiClustering:
    def __init__(self, data_path):
        """Initialize with path to CSV file"""
        self.data_path = data_path
        self.data = None
        self.features = None
        self.scaler = StandardScaler()
        
    def load_data(self, sample_fraction=0.1):
        """Load data from CSV file"""
        print(f"Loading data from {self.data_path}...")
        
        try:
            # Check file size and load accordingly
            file_size = os.path.getsize(self.data_path) / (1024**3)  # GB
            
            if file_size > 0.5:  # If larger than 0.5GB, sample
                print(f"Large file detected ({file_size:.2f} GB). Sampling data for faster processing...")
                # Read first 500,000 rows for initial analysis
                self.data = pd.read_csv(self.data_path, nrows=500000)
            else:
                self.data = pd.read_csv(self.data_path)
                
            print(f"✅ Successfully loaded {len(self.data):,} records")
            print(f"📊 Columns available: {list(self.data.columns)}")
            return True
            
        except FileNotFoundError:
            print(f"❌ Error: File not found at {self.data_path}")
            print("Please check:")
            print("1. The file exists in the 'data' folder")
            print("2. The filename is exactly 'yellow_tripdata_2015-01.csv'")
            return False
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def preprocess_data(self):
        """Clean and prepare the data for clustering"""
        print("\n🔧 Preprocessing data...")
        
        # Make a copy for cleaning
        data_clean = self.data.copy()
        
        # Display initial info
        print(f"Initial records: {len(data_clean):,}")
        
        # Basic cleaning
        # Remove records with invalid fares and distances
        mask = (
            (data_clean['fare_amount'] > 0) &
            (data_clean['fare_amount'] <= 200) &
            (data_clean['trip_distance'] > 0) &
            (data_clean['trip_distance'] <= 100) &
            (data_clean['passenger_count'] > 0) &
            (data_clean['passenger_count'] <= 6)
        )
        
        data_clean = data_clean[mask].copy()
        print(f"After basic cleaning: {len(data_clean):,} records")
        
        # Handle datetime columns
        datetime_cols = ['tpep_pickup_datetime', 'tpep_dropoff_datetime']
        for col in datetime_cols:
            if col in data_clean.columns:
                data_clean[col] = pd.to_datetime(data_clean[col], errors='coerce')
        
        # Create temporal features
        data_clean['pickup_hour'] = data_clean['tpep_pickup_datetime'].dt.hour
        data_clean['pickup_dayofweek'] = data_clean['tpep_pickup_datetime'].dt.dayofweek
        data_clean['pickup_day'] = data_clean['tpep_pickup_datetime'].dt.day
        
        # Calculate trip duration
        data_clean['trip_duration'] = (
            data_clean['tpep_dropoff_datetime'] - data_clean['tpep_pickup_datetime']
        ).dt.total_seconds() / 60  # Convert to minutes
        
        # Remove unrealistic durations
        data_clean = data_clean[data_clean['trip_duration'].between(1, 180)]
        
        # Calculate speed
        data_clean['speed_mph'] = data_clean['trip_distance'] / (data_clean['trip_duration'] / 60)
        data_clean = data_clean[data_clean['speed_mph'].between(1, 60)]
        
        # Fare efficiency
        data_clean['fare_per_mile'] = data_clean['fare_amount'] / data_clean['trip_distance']
        data_clean = data_clean[data_clean['fare_per_mile'].between(1, 15)]
        
        # Select features for clustering
        feature_columns = [
            'trip_duration', 'trip_distance', 'fare_amount', 
            'tip_amount', 'tolls_amount', 'pickup_hour', 'pickup_dayofweek',
            'speed_mph', 'fare_per_mile', 'passenger_count'
        ]
        
        # Use only available columns
        available_features = [col for col in feature_columns if col in data_clean.columns]
        self.features = data_clean[available_features].dropna()
        
        print(f"✅ Final feature set: {available_features}")
        print(f"📈 Records available for clustering: {len(self.features):,}")
        
        # Standardize features
        self.features_scaled = self.scaler.fit_transform(self.features)
        
        self.data = data_clean
        return True

    def find_optimal_k(self, max_k=8):
        """Find the best number of clusters using elbow method"""
        print(f"\n🔍 Finding optimal number of clusters (testing k=2 to {max_k})...")
        
        wcss = []  # Within-cluster sum of squares
        silhouette_scores = []
        
        for k in range(2, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(self.features_scaled)
            wcss.append(kmeans.inertia_)
            
            score = silhouette_score(self.features_scaled, kmeans.labels_)
            silhouette_scores.append(score)
            print(f"k={k}: WCSS = {kmeans.inertia_:.2f}, Silhouette = {score:.3f}")
        
        # Plot results
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Elbow curve
        ax1.plot(range(2, max_k + 1), wcss, 'bo-', linewidth=2, markersize=8)
        ax1.set_xlabel('Number of Clusters (k)')
        ax1.set_ylabel('Within-Cluster Sum of Squares')
        ax1.set_title('Elbow Method - Optimal k Selection')
        ax1.grid(True, alpha=0.3)
        
        # Silhouette scores
        ax2.plot(range(2, max_k + 1), silhouette_scores, 'ro-', linewidth=2, markersize=8)
        ax2.set_xlabel('Number of Clusters (k)')
        ax2.set_ylabel('Silhouette Score')
        ax2.set_title('Silhouette Scores - Cluster Quality')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/optimal_k_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Find optimal k (highest silhouette score)
        optimal_k = np.argmax(silhouette_scores) + 2
        print(f"🎯 Recommended number of clusters: {optimal_k}")
        
        return optimal_k, wcss, silhouette_scores

    def perform_kmeans(self, n_clusters=5):
        """Perform K-Means clustering"""
        print(f"\n🎯 Performing K-Means clustering with {n_clusters} clusters...")
        
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.cluster_labels = self.kmeans.fit_predict(self.features_scaled)
        self.features['cluster'] = self.cluster_labels
        
        score = silhouette_score(self.features_scaled, self.cluster_labels)
        print(f"📊 Silhouette Score: {score:.3f}")
        
        return score

    def perform_tsne(self, sample_size=5000):
        """Create 2D visualization using t-SNE"""
        print("\n🖼️ Creating t-SNE visualization...")
        
        # Sample data for t-SNE (computationally expensive)
        if len(self.features_scaled) > sample_size:
            indices = np.random.choice(len(self.features_scaled), sample_size, replace=False)
            tsne_data = self.features_scaled[indices]
            tsne_labels = self.cluster_labels[indices]
            tsne_features = self.features.iloc[indices].copy()
        else:
            tsne_data = self.features_scaled
            tsne_labels = self.cluster_labels
            tsne_features = self.features.copy()
        
        self.tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        self.tsne_results = self.tsne.fit_transform(tsne_data)
        
        tsne_features['tsne_x'] = self.tsne_results[:, 0]
        tsne_features['tsne_y'] = self.tsne_results[:, 1]
        tsne_features['cluster'] = tsne_labels
        
        self.tsne_features = tsne_features
        return tsne_features

    def visualize_clusters(self):
        """Create comprehensive visualizations"""
        print("\n📈 Creating cluster visualizations...")
        
        # Ensure results directory exists
        os.makedirs('results/plots', exist_ok=True)
        
        fig = plt.figure(figsize=(20, 15))
        
        # 1. t-SNE plot
        ax1 = plt.subplot(2, 2, 1)
        scatter = ax1.scatter(
            self.tsne_features['tsne_x'], 
            self.tsne_features['tsne_y'], 
            c=self.tsne_features['cluster'], 
            cmap='tab10', alpha=0.6, s=10
        )
        ax1.set_title('t-SNE: 2D Visualization of Taxi Trip Clusters', fontsize=14, fontweight='bold')
        ax1.set_xlabel('t-SNE Component 1')
        ax1.set_ylabel('t-SNE Component 2')
        plt.colorbar(scatter, ax=ax1)
        
        # 2. Cluster distribution
        ax2 = plt.subplot(2, 2, 2)
        cluster_counts = self.features['cluster'].value_counts().sort_index()
        bars = ax2.bar(range(len(cluster_counts)), cluster_counts.values, 
                      color=plt.cm.Set3(np.linspace(0, 1, len(cluster_counts))))
        ax2.set_title('Cluster Size Distribution', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Cluster ID')
        ax2.set_ylabel('Number of Trips')
        ax2.set_xticks(range(len(cluster_counts)))
        ax2.set_xticklabels([f'Cluster {i}' for i in cluster_counts.index])
        
        # Add value labels on bars
        for i, (cluster_id, count) in enumerate(cluster_counts.items()):
            ax2.text(i, count + max(cluster_counts.values)*0.01, f'{count:,}', 
                    ha='center', va='bottom', fontweight='bold')
        
        # 3. Feature means by cluster (heatmap)
        ax3 = plt.subplot(2, 2, 3)
        cluster_means = self.features.groupby('cluster').mean()
        # Remove non-feature columns
        plot_data = cluster_means.drop(['tsne_x', 'tsne_y'] if 'tsne_x' in cluster_means.columns else [], 
                                      axis=1, errors='ignore')
        
        # Normalize for better visualization
        plot_data_normalized = (plot_data - plot_data.mean()) / plot_data.std()
        
        im = ax3.imshow(plot_data_normalized.T, cmap='coolwarm', aspect='auto')
        ax3.set_title('Normalized Feature Means by Cluster', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Cluster ID')
        ax3.set_ylabel('Features')
        ax3.set_xticks(range(len(cluster_means)))
        ax3.set_xticklabels([f'C{i}' for i in cluster_means.index])
        ax3.set_yticks(range(len(plot_data_normalized.columns)))
        ax3.set_yticklabels(plot_data_normalized.columns, rotation=45)
        plt.colorbar(im, ax=ax3)
        
        # 4. Temporal pattern - trips by hour
        ax4 = plt.subplot(2, 2, 4)
        hourly_patterns = pd.crosstab(self.features['pickup_hour'], self.features['cluster'], normalize='columns')
        hourly_patterns.plot(ax=ax4, linewidth=2)
        ax4.set_title('Hourly Distribution Patterns by Cluster', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Hour of Day')
        ax4.set_ylabel('Proportion of Trips')
        ax4.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/cluster_analysis_comprehensive.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Visualizations saved to 'results/' folder")

    def analyze_cluster_characteristics(self):
        """Analyze and interpret each cluster"""
        print("\n📊 Analyzing cluster characteristics...")
        
        # Add cluster labels to the full dataset
        self.data = self.data.loc[self.features.index].copy()
        self.data['cluster'] = self.features['cluster']
        
        # Calculate cluster statistics
        cluster_stats = self.features.groupby('cluster').agg({
            'trip_duration': ['mean', 'std'],
            'trip_distance': ['mean', 'std'],
            'fare_amount': ['mean', 'std'],
            'pickup_hour': ['mean', 'std'],
            'speed_mph': ['mean', 'std'],
            'passenger_count': ['mean', 'std']
        }).round(2)
        
        print("📈 Cluster Statistics:")
        print(cluster_stats)
        
        # Interpret clusters based on characteristics
        print("\n🎯 Cluster Interpretations:")
        interpretations = []
        
        for cluster_id in sorted(self.features['cluster'].unique()):
            cluster_data = self.features[self.features['cluster'] == cluster_id]
            size = len(cluster_data)
            
            # Get key characteristics
            avg_duration = cluster_data['trip_duration'].mean()
            avg_distance = cluster_data['trip_distance'].mean()
            avg_fare = cluster_data['fare_amount'].mean()
            avg_hour = cluster_data['pickup_hour'].mean()
            avg_speed = cluster_data['speed_mph'].mean()
            
            # Determine cluster type
            if avg_distance > 10 and avg_fare > 30:
                cluster_type = "🚗 Long-distance/Airport trips"
            elif avg_distance < 2 and avg_duration < 10:
                cluster_type = "🏙️ Short urban hops"
            elif avg_hour < 6 or avg_hour > 22:
                cluster_type = "🌙 Late-night trips"
            elif avg_speed < 10:
                cluster_type = "🚦 Slow traffic trips"
            elif avg_fare / avg_distance > 5:
                cluster_type = "💵 Premium fare trips"
            else:
                cluster_type = "🔄 Standard trips"
            
            interpretations.append({
                'cluster': cluster_id,
                'size': size,
                'type': cluster_type,
                'avg_duration': avg_duration,
                'avg_distance': avg_distance,
                'avg_fare': avg_fare,
                'avg_hour': avg_hour
            })
            
            print(f"Cluster {cluster_id}: {cluster_type}")
            print(f"   Size: {size:,} trips | Duration: {avg_duration:.1f}min | Distance: {avg_distance:.1f}mi")
            print(f"   Fare: ${avg_fare:.2f} | Avg Hour: {int(avg_hour):02d}:00 | Speed: {avg_speed:.1f} mph")
            print()
        
        return interpretations