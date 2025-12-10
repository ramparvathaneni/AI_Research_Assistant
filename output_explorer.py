"""
AI Research Assistant - Output Analysis & Visualization Notebook
==================================================================

This script demonstrates how to load and analyze the outputs from
the AI Research Assistant pipeline.

Run this in Jupyter or as a standalone Python script to explore results.
"""

import json
import pandas as pd
import os
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

class ResearchAnalysisExplorer:
    """Interactive explorer for research analysis outputs."""
    
    def __init__(self, output_dir: str = './outputs'):
        self.output_dir = output_dir
        self.query_results = None
        self.trends = None
        self.multi_agent_report = None
        self.concept_network = None
        self.temporal_analysis = None
        self.author_expertise = None
        self.load_all()
    
    def load_all(self):
        """Load all output files."""
        print("📂 Loading analysis outputs...\n")
        
        # Load query results
        qr_path = os.path.join(self.output_dir, 'query_results.csv')
        if os.path.exists(qr_path):
            self.query_results = pd.read_csv(qr_path)
            print(f"✅ Loaded query_results.csv ({len(self.query_results)} rows)")
        
        # Load trends
        tr_path = os.path.join(self.output_dir, 'trends.json')
        if os.path.exists(tr_path):
            with open(tr_path, 'r') as f:
                self.trends = json.load(f)
            print(f"✅ Loaded trends.json ({len(self.trends)} clusters)")
        
        # Load multi-agent report
        ma_path = os.path.join(self.output_dir, 'multi_agent_analysis.json')
        if os.path.exists(ma_path):
            with open(ma_path, 'r') as f:
                self.multi_agent_report = json.load(f)
            print(f"✅ Loaded multi_agent_analysis.json")
        
        # Load concept network
        cn_path = os.path.join(self.output_dir, 'concept_network.json')
        if os.path.exists(cn_path):
            with open(cn_path, 'r') as f:
                self.concept_network = json.load(f)
            print(f"✅ Loaded concept_network.json")
        
        # Load temporal analysis
        ta_path = os.path.join(self.output_dir, 'temporal_analysis.json')
        if os.path.exists(ta_path):
            with open(ta_path, 'r') as f:
                self.temporal_analysis = json.load(f)
            print(f"✅ Loaded temporal_analysis.json")
        
        # Load author expertise
        ae_path = os.path.join(self.output_dir, 'author_expertise.json')
        if os.path.exists(ae_path):
            with open(ae_path, 'r') as f:
                self.author_expertise = json.load(f)
            print(f"✅ Loaded author_expertise.json ({len(self.author_expertise)} experts)")
        
        print()
    
    # ========== QUERY RESULTS ANALYSIS ==========
    
    def summary_statistics(self):
        """Print summary statistics of retrieved papers."""
        if self.query_results is None:
            print("❌ Query results not available")
            return
        
        print("="*60)
        print("📊 QUERY RESULTS SUMMARY")
        print("="*60)
        print(f"\nTotal papers retrieved: {len(self.query_results)}")
        print(f"Average relevance score: {self.query_results['score'].mean():.4f}")
        print(f"Score range: {self.query_results['score'].min():.4f} - {self.query_results['score'].max():.4f}")
        
        print("\n📄 Top Retrieved Papers:")
        print("-" * 60)
        for idx, row in self.query_results.head(5).iterrows():
            print(f"\n{idx+1}. {row['title']}")
            print(f"   📊 Score: {row['score']:.4f}")
            print(f"   👥 Authors: {row['authors']}")
            print(f"   📅 Year: {row['year']}")
            if 'summary' in row and pd.notna(row['summary']):
                summary = str(row['summary'])[:150] + "..."
                print(f"   📝 Summary: {summary}")
    
    def analyze_by_year(self):
        """Analyze papers by publication year."""
        if self.query_results is None:
            print("❌ Query results not available")
            return
        
        print("\n" + "="*60)
        print("📈 PAPERS BY YEAR")
        print("="*60)
        
        year_counts = self.query_results.groupby('year').size().sort_index()
        print(year_counts.to_string())
        
        # Simple text-based chart
        print("\nDistribution:")
        for year, count in year_counts.items():
            bar = "█" * min(count, 30)
            print(f"{year}: {bar} ({count})")
    
    def extract_common_keywords(self, top_k: int = 10):
        """Extract most common keywords across papers."""
        if self.query_results is None:
            print("❌ Query results not available")
            return
        
        print("\n" + "="*60)
        print(f"🔑 TOP {top_k} KEYWORDS")
        print("="*60 + "\n")
        
        # Note: keywords would need to be in results or extracted from summaries
        print("(Keywords extracted from concept network analysis)")
        if self.concept_network and 'concepts' in self.concept_network:
            concepts = self.concept_network['concepts'][:top_k]
            for i, concept in enumerate(concepts, 1):
                print(f"{i:2d}. {concept}")
    
    # ========== TREND ANALYSIS ==========
    
    def analyze_trends(self):
        """Analyze detected research trends."""
        if self.trends is None:
            print("❌ Trends not available")
            return
        
        print("\n" + "="*60)
        print("🔍 RESEARCH TRENDS")
        print("="*60 + "\n")
        
        for i, trend in enumerate(self.trends, 1):
            print(f"\nTrend Cluster {trend['cluster_id']}:")
            print(f"  📊 Size: {trend['size']} passages")
            print(f"  🔑 Top terms: {', '.join(trend['top_terms'][:5])}")
            print(f"  📌 Sample: {trend['sample_passage'][:100]}...")
    
    # ========== MULTI-AGENT ANALYSIS ==========
    
    def analyze_gaps(self):
        """Analyze identified research gaps."""
        if not self.multi_agent_report:
            print("❌ Multi-agent report not available")
            return
        
        print("\n" + "="*60)
        print("🔍 IDENTIFIED RESEARCH GAPS")
        print("="*60 + "\n")
        
        gap_data = self.multi_agent_report.get('agents', {}).get('gap_detection', {})
        
        print(f"Total gaps identified: {gap_data.get('total_gaps', 0)}")
        print(f"Gap clusters: {gap_data.get('gap_clusters', 0)}")
        
        for cluster in gap_data.get('top_clusters', [])[:3]:
            print(f"\n📌 Cluster {cluster['cluster_id']}:")
            print(f"   Size: {cluster['size']}")
            if cluster.get('gaps'):
                gap = cluster['gaps'][0]
                print(f"   Title: {gap.get('title', 'N/A')}")
                print(f"   Description: {gap.get('description', 'N/A')[:150]}...")
    
    def analyze_influential_papers(self):
        """Analyze influential papers by citation metrics."""
        if not self.multi_agent_report:
            print("❌ Multi-agent report not available")
            return
        
        print("\n" + "="*60)
        print("🏆 INFLUENTIAL PAPERS (Citation Network)")
        print("="*60 + "\n")
        
        influential = self.multi_agent_report.get('agents', {}).get('citation_analysis', {}).get('influential_papers', [])
        
        for i, paper in enumerate(influential[:10], 1):
            print(f"{i:2d}. {paper.get('title', 'Unknown')}")
            print(f"    📊 Citation Score: {paper.get('citations_score', 0):.4f}")
            print(f"    📈 Citation Count: {paper.get('citation_count', 0)}")
            print()
    
    def analyze_insights(self):
        """Analyze generated research insights."""
        if not self.multi_agent_report:
            print("❌ Multi-agent report not available")
            return
        
        print("\n" + "="*60)
        print("💡 KEY RESEARCH INSIGHTS")
        print("="*60 + "\n")
        
        insights = self.multi_agent_report.get('agents', {}).get('insights', {}).get('insights_summary', [])
        
        for insight in insights[:5]:
            print(f"\n🎯 {insight.get('title', 'Unknown Insight')}")
            print(f"   Type: {insight.get('type', 'unknown')}")
            print(f"   Confidence: {insight.get('confidence', 0.0):.2%}")
            print(f"   Description: {insight.get('description', 'N/A')}")
            if insight.get('implications'):
                print(f"   💼 Implications: {insight.get('implications')}")
    
    # ========== AUTHOR EXPERTISE ==========
    
    def show_top_experts(self, top_k: int = 10):
        """Display top experts in the field."""
        if not self.author_expertise:
            print("❌ Author expertise not available")
            return
        
        print("\n" + "="*60)
        print(f"👥 TOP {top_k} EXPERTS")
        print("="*60 + "\n")
        
        for i, expert in enumerate(self.author_expertise[:top_k], 1):
            print(f"{i:2d}. {expert.get('name', 'Unknown')}")
            print(f"    📚 Papers: {expert.get('paper_count', 0)}")
            print(f"    📊 H-index (est.): {expert.get('h_index_estimate', 0)}")
            print(f"    🤝 Collaborators: {len(expert.get('co_authors', []))}")
            
            keywords = expert.get('keywords', [])
            if keywords:
                print(f"    🔑 Focus: {', '.join(keywords[:3])}")
            print()
    
    # ========== TEMPORAL ANALYSIS ==========
    
    def show_emerging_topics(self):
        """Show emerging research topics."""
        if not self.temporal_analysis:
            print("❌ Temporal analysis not available")
            return
        
        print("\n" + "="*60)
        print("🚀 EMERGING TOPICS")
        print("="*60 + "\n")
        
        emerging = self.temporal_analysis.get('emerging_topics', [])
        
        for topic in emerging[:10]:
            print(f"📈 {topic.get('topic', 'Unknown')}")
            print(f"   First appearance: {topic.get('first_appearance_year', 'Unknown')}")
            print(f"   Type: {topic.get('trend_type', 'emerging')}")
            print()
    
    # ========== CONCEPT ANALYSIS ==========
    
    def show_concept_clusters(self):
        """Display concept clusters."""
        if not self.concept_network:
            print("❌ Concept network not available")
            return
        
        print("\n" + "="*60)
        print("🧠 CONCEPT CLUSTERS")
        print("="*60 + "\n")
        
        clusters = self.concept_network.get('concept_clusters', [])
        
        for cluster in clusters[:5]:
            print(f"\n🔗 Cluster {cluster['cluster_id']}")
            print(f"   Size: {cluster['size']} concepts")
            print(f"   Density: {cluster['density']:.3f}")
            print(f"   Concepts: {', '.join(cluster['concepts'][:5])}")
    
    # ========== GENERATE REPORT ==========
    
    def generate_comprehensive_report(self, output_file: str = 'research_report.txt'):
        """Generate comprehensive analysis report."""
        print("\n" + "="*60)
        print("📄 GENERATING COMPREHENSIVE REPORT")
        print("="*60)
        
        with open(output_file, 'w') as f:
            f.write("="*60 + "\n")
            f.write("AI RESEARCH ASSISTANT - COMPREHENSIVE ANALYSIS REPORT\n")
            f.write("="*60 + "\n\n")
            
            # Summary statistics
            if self.query_results is not None:
                f.write("QUERY RESULTS SUMMARY\n")
                f.write(f"Papers retrieved: {len(self.query_results)}\n")
                f.write(f"Average relevance: {self.query_results['score'].mean():.4f}\n\n")
            
            # Top papers
            if self.query_results is not None:
                f.write("TOP PAPERS:\n")
                for idx, row in self.query_results.head(5).iterrows():
                    f.write(f"\n{idx+1}. {row['title']}\n")
                    f.write(f"   Score: {row['score']:.4f}, Year: {row['year']}\n")
            
            # Trends
            if self.trends:
                f.write("\n\nRESEARCH TRENDS:\n")
                for trend in self.trends[:3]:
                    f.write(f"\nCluster {trend['cluster_id']}: {', '.join(trend['top_terms'][:3])}\n")
            
            # Gaps
            if self.multi_agent_report:
                f.write("\n\nRESEARCH GAPS IDENTIFIED:\n")
                gap_data = self.multi_agent_report.get('agents', {}).get('gap_detection', {})
                f.write(f"Total gaps: {gap_data.get('total_gaps', 0)}\n")
            
            # Experts
            if self.author_expertise:
                f.write("\n\nTOP EXPERTS:\n")
                for expert in self.author_expertise[:5]:
                    f.write(f"\n{expert.get('name', 'Unknown')}: {expert.get('paper_count', 0)} papers\n")
        
        print(f"\n✅ Report saved to {output_file}")


# ========== EXAMPLE USAGE ==========

if __name__ == '__main__':
    # Initialize explorer
    explorer = ResearchAnalysisExplorer('./outputs')
    
    # Run analyses
    print("\n" + "🔬 STARTING ANALYSIS EXPLORER\n")
    
    explorer.summary_statistics()
    explorer.analyze_by_year()
    explorer.extract_common_keywords(top_k=10)
    explorer.analyze_trends()
    explorer.analyze_gaps()
    explorer.analyze_influential_papers()
    explorer.analyze_insights()
    explorer.show_top_experts()
    explorer.show_emerging_topics()
    explorer.show_concept_clusters()
    
    # Generate comprehensive report
    explorer.generate_comprehensive_report('./research_report.txt')
    
    print("\n" + "="*60)
    print("✅ ANALYSIS COMPLETE")
    print("="*60)
    print("\n📁 Check the outputs directory for detailed JSON files")
    print("📄 Review research_report.txt for summary findings")
