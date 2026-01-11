"""
Aadhaar Inclusion Gap - Complete ML Pipeline & API
Pre-processes all data, runs ML analysis, serves insights to frontend
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List
import glob
import warnings
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

app = FastAPI(title="Aadhaar Inclusion Gap Analytics API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global storage for processed insights
INSIGHTS_CACHE = {
    'last_updated': None,
    'insights': [],
    'predictions': [],
    'trends': {},
    'anomalies': [],
    'recommendations': []
}


class AadhaarMLPipeline:
    """Complete ML Pipeline - Load, Clean, Analyze, Predict"""
    
    def __init__(self, data_path='./data'):
        self.data_path = Path(data_path)
        self.enrolment_df = None
        self.demographic_df = None
        self.biometric_df = None
        self.master_df = None
        
    def load_all_data(self):
        """Load all CSV files from data directory"""
        print("📁 Loading data files...")
        
        # Load enrolment files
        enrolment_files = glob.glob(str(self.data_path / 'enrolment' / '*.csv'))
        if enrolment_files:
            enrolment_dfs = [pd.read_csv(f) for f in enrolment_files]
            self.enrolment_df = pd.concat(enrolment_dfs, ignore_index=True)
            self.enrolment_df.columns = self.enrolment_df.columns.str.strip().str.lower()
            print(f"✅ Loaded {len(enrolment_files)} enrolment files: {len(self.enrolment_df):,} rows")
        
        # Load demographic files
        demographic_files = glob.glob(str(self.data_path / 'demographic' / '*.csv'))
        if demographic_files:
            demographic_dfs = [pd.read_csv(f) for f in demographic_files]
            self.demographic_df = pd.concat(demographic_dfs, ignore_index=True)
            self.demographic_df.columns = self.demographic_df.columns.str.strip().str.lower()
            print(f"✅ Loaded {len(demographic_files)} demographic files: {len(self.demographic_df):,} rows")
        
        # Load biometric files
        biometric_files = glob.glob(str(self.data_path / 'biometric' / '*.csv'))
        if biometric_files:
            biometric_dfs = [pd.read_csv(f) for f in biometric_files]
            self.biometric_df = pd.concat(biometric_dfs, ignore_index=True)
            self.biometric_df.columns = self.biometric_df.columns.str.strip().str.lower()
            print(f"✅ Loaded {len(biometric_files)} biometric files: {len(self.biometric_df):,} rows")
    
    def clean_data(self):
        """Clean and preprocess all datasets"""
        print("🧹 Cleaning data...")
        
        for df_name in ['enrolment_df', 'demographic_df', 'biometric_df']:
            df = getattr(self, df_name, None)
            if df is not None:
                # Parse dates
                if 'date' in df.columns:
                    df['date'] = pd.to_datetime(df['date'], errors='coerce')
                
                # Clean text columns
                for col in ['state', 'district']:
                    if col in df.columns:
                        df[col] = df[col].str.strip().str.title()
                
                # Fill numeric NaNs with 0
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                df[numeric_cols] = df[numeric_cols].fillna(0)
                
                # Remove duplicates
                df.drop_duplicates(inplace=True)
                
                setattr(self, df_name, df)
        
        print("✅ Data cleaned")
    
    def detect_anomalies(self) -> List[Dict]:
        """Detect anomalies in enrolment patterns"""
        anomalies = []
        
        if self.biometric_df is not None and 'date' in self.biometric_df.columns:
            # Aggregate by date
            daily = self.biometric_df.groupby('date')[['bio_age_5_17', 'bio_age_17_']].sum()
            daily['total'] = daily.sum(axis=1)
            
            # Detect outliers using IQR method
            Q1 = daily['total'].quantile(0.25)
            Q3 = daily['total'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = daily[(daily['total'] < lower_bound) | (daily['total'] > upper_bound)]
            
            for date, row in outliers.head(5).iterrows():
                anomalies.append({
                    'type': 'spike' if row['total'] > upper_bound else 'drop',
                    'date': date.strftime('%Y-%m-%d'),
                    'value': int(row['total']),
                    'expected_range': f"{int(lower_bound)}-{int(upper_bound)}",
                    'severity': 'high' if abs(row['total'] - daily['total'].median()) > 2*IQR else 'medium'
                })
        
        return anomalies
    
    def forecast_district_trends(self, data_type='biometric') -> List[Dict]:
        """Forecast trends for each district"""
        predictions = []
        
        df_map = {
            'biometric': (self.biometric_df, ['bio_age_5_17', 'bio_age_17_']),
            'demographic': (self.demographic_df, ['demo_age_5_17', 'demo_age_17_']),
            'enrolment': (self.enrolment_df, ['age_0_5', 'age_5_17', 'age_18_greater'])
        }
        
        df, value_cols = df_map.get(data_type, (None, []))
        
        if df is None or 'district' not in df.columns or 'date' not in df.columns:
            return predictions
        
        # Get top districts by volume
        district_totals = df.groupby('district')[value_cols].sum().sum(axis=1).sort_values(ascending=False)
        top_districts = district_totals.head(30).index
        
        for district in top_districts:
            district_data = df[df['district'] == district].copy()
            
            if len(district_data) < 3:
                continue
            
            # Time series for this district
            ts = district_data.groupby('date')[value_cols].sum()
            ts['total'] = ts.sum(axis=1)
            ts = ts.reset_index().sort_values('date')
            
            if len(ts) < 3:
                continue
            
            # Linear regression forecast
            ts['days'] = (ts['date'] - ts['date'].min()).dt.days
            X = ts['days'].values.reshape(-1, 1)
            y = ts['total'].values
            
            model = LinearRegression()
            model.fit(X, y)
            
            # Predict next 12 months
            last_day = ts['days'].max()
            future_days = np.array([last_day + 365]).reshape(-1, 1)
            future_pred = model.predict(future_days)[0]
            
            # Calculate growth rate
            current_avg = ts['total'].tail(3).mean()
            growth_rate = ((future_pred - current_avg) / current_avg * 100) if current_avg > 0 else 0
            
            # Get state for this district
            state = district_data['state'].mode()[0] if 'state' in district_data.columns else 'Unknown'
            
            predictions.append({
                'district': district,
                'state': state,
                'current_volume': int(current_avg),
                'predicted_volume': int(future_pred),
                'growth_rate': round(growth_rate, 2),
                'trend': 'increasing' if growth_rate > 5 else 'decreasing' if growth_rate < -5 else 'stable',
                'data_type': data_type,
                'confidence': 'high' if len(ts) > 10 else 'medium' if len(ts) > 5 else 'low'
            })
        
        # Sort by absolute growth rate
        predictions.sort(key=lambda x: abs(x['growth_rate']), reverse=True)
        
        return predictions
    
    def identify_inclusion_gaps(self) -> List[Dict]:
        """Identify regions/demographics being left behind"""
        gaps = []
        
        if self.enrolment_df is not None:
            # Age group gaps
            if all(col in self.enrolment_df.columns for col in ['age_0_5', 'age_5_17', 'age_18_greater']):
                age_totals = self.enrolment_df[['age_0_5', 'age_5_17', 'age_18_greater']].sum()
                total = age_totals.sum()
                
                if total > 0:
                    child_pct = (age_totals['age_0_5'] / total) * 100
                    if child_pct < 5:  # Less than 5% is concerning
                        gaps.append({
                            'type': 'age_group',
                            'category': 'Children (0-5 years)',
                            'percentage': round(child_pct, 2),
                            'severity': 'high',
                            'description': f'Only {child_pct:.1f}% of enrolments are children aged 0-5'
                        })
            
            # Regional gaps - find districts with low enrolment
            if 'district' in self.enrolment_df.columns:
                district_totals = self.enrolment_df.groupby('district')[['age_0_5', 'age_5_17', 'age_18_greater']].sum().sum(axis=1)
                bottom_districts = district_totals.nsmallest(10)
                
                for district, total in bottom_districts.items():
                    if total < district_totals.median() * 0.3:  # Less than 30% of median
                        gaps.append({
                            'type': 'regional',
                            'category': district,
                            'volume': int(total),
                            'severity': 'medium',
                            'description': f'{district} has only {int(total):,} enrolments (well below median)'
                        })
        
        # Update coverage gaps
        if self.biometric_df is not None and self.enrolment_df is not None:
            # Districts with enrolment but low biometric updates
            enrol_districts = set(self.enrolment_df['district'].unique()) if 'district' in self.enrolment_df.columns else set()
            bio_districts = set(self.biometric_df['district'].unique()) if 'district' in self.biometric_df.columns else set()
            
            missing_updates = enrol_districts - bio_districts
            for district in list(missing_updates)[:5]:
                gaps.append({
                    'type': 'update_coverage',
                    'category': district,
                    'severity': 'medium',
                    'description': f'{district} has enrolments but minimal biometric updates'
                })
        
        return gaps
    
    def generate_insights(self) -> List[Dict]:
        """Generate actionable insights"""
        insights = []
        
        # Insight 1: Growth hotspots
        bio_predictions = self.forecast_district_trends('biometric')
        if bio_predictions:
            high_growth = [p for p in bio_predictions if p['growth_rate'] > 20]
            
            if high_growth:
                top_district = high_growth[0]
                insights.append({
                    'category': 'capacity_planning',
                    'title': 'High Growth District Identified',
                    'description': f"{top_district['district']} ({top_district['state']}) is projected to experience a {abs(top_district['growth_rate']):.1f}% surge in biometric updates over the next year",
                    'impact': 'high',
                    'recommendation': f"Increase biometric update center capacity in {top_district['district']} by at least 25%",
                    'data': top_district
                })
        
        # Insight 2: Declining regions
        if bio_predictions:
            declining = [p for p in bio_predictions if p['growth_rate'] < -15]
            
            if declining:
                insights.append({
                    'category': 'engagement',
                    'title': f'{len(declining)} Districts Show Declining Update Rates',
                    'description': f"Districts including {', '.join([d['district'] for d in declining[:3]])} show significant decline in biometric updates",
                    'impact': 'medium',
                    'recommendation': 'Launch awareness campaigns in declining regions; investigate barriers to updates',
                    'data': declining[:5]
                })
        
        # Insight 3: Time-based patterns
        if self.enrolment_df is not None and 'date' in self.enrolment_df.columns:
            monthly = self.enrolment_df.groupby(self.enrolment_df['date'].dt.to_period('M')).size()
            
            if len(monthly) > 3:
                peak_month = monthly.idxmax()
                low_month = monthly.idxmin()
                
                insights.append({
                    'category': 'temporal_trends',
                    'title': 'Seasonal Enrolment Patterns Detected',
                    'description': f"Peak enrolments in {peak_month} ({monthly.max():,}), lowest in {low_month} ({monthly.min():,})",
                    'impact': 'medium',
                    'recommendation': 'Optimize staff allocation based on seasonal demand patterns',
                    'data': {'peak': str(peak_month), 'low': str(low_month)}
                })
        
        # Insight 4: State-level disparities
        if self.enrolment_df is not None and 'state' in self.enrolment_df.columns:
            state_totals = self.enrolment_df.groupby('state').size().sort_values(ascending=False)
            
            if len(state_totals) > 1:
                top_state = state_totals.index[0]
                bottom_state = state_totals.index[-1]
                ratio = state_totals.iloc[0] / state_totals.iloc[-1]
                
                if ratio > 10:
                    insights.append({
                        'category': 'equity',
                        'title': 'Significant State-Level Disparities',
                        'description': f"{top_state} has {ratio:.1f}x more enrolments than {bottom_state}",
                        'impact': 'high',
                        'recommendation': f'Investigate and address barriers to enrolment in {bottom_state}',
                        'data': {'top': top_state, 'bottom': bottom_state, 'ratio': round(ratio, 2)}
                    })
        
        return insights
    
    def generate_recommendations(self) -> List[Dict]:
        """Generate policy recommendations"""
        recommendations = []
        
        gaps = self.identify_inclusion_gaps()
        predictions = self.forecast_district_trends('biometric')
        
        # Recommendation 1: Capacity expansion
        high_growth_districts = [p for p in predictions if p['growth_rate'] > 15]
        if high_growth_districts:
            recommendations.append({
                'priority': 'high',
                'category': 'infrastructure',
                'title': 'Expand Update Centers in High-Growth Districts',
                'description': f"Allocate resources to expand biometric update infrastructure in {len(high_growth_districts)} high-growth districts",
                'affected_districts': [d['district'] for d in high_growth_districts[:5]],
                'estimated_impact': f"{sum(p['predicted_volume'] - p['current_volume'] for p in high_growth_districts):,} additional updates/year"
            })
        
        # Recommendation 2: Address gaps
        age_gaps = [g for g in gaps if g['type'] == 'age_group']
        if age_gaps:
            recommendations.append({
                'priority': 'high',
                'category': 'inclusion',
                'title': 'Targeted Outreach for Underrepresented Age Groups',
                'description': 'Launch specific campaigns for age groups showing low enrolment rates',
                'affected_groups': [g['category'] for g in age_gaps],
                'estimated_impact': 'Improve coverage for vulnerable populations'
            })
        
        # Recommendation 3: Digital divide
        regional_gaps = [g for g in gaps if g['type'] == 'regional']
        if regional_gaps:
            recommendations.append({
                'priority': 'medium',
                'category': 'accessibility',
                'title': 'Mobile Enrolment Units for Low-Coverage Areas',
                'description': f"Deploy mobile units to {len(regional_gaps)} districts with below-average enrolment",
                'affected_districts': [g['category'] for g in regional_gaps[:5]],
                'estimated_impact': 'Reduce geographical barriers to enrolment'
            })
        
        return recommendations
    
    def get_summary_statistics(self) -> Dict:
        """Get overall summary stats"""
        stats = {}
        
        if self.enrolment_df is not None:
            stats['total_enrolments'] = int(len(self.enrolment_df))
            if 'date' in self.enrolment_df.columns:
                min_date = self.enrolment_df['date'].min()
                max_date = self.enrolment_df['date'].max()
                stats['date_range'] = {
                    'start': min_date.strftime('%Y-%m-%d') if pd.notna(min_date) else 'N/A',
                    'end': max_date.strftime('%Y-%m-%d') if pd.notna(max_date) else 'N/A'
                }
            if 'district' in self.enrolment_df.columns:
                stats['unique_districts'] = int(self.enrolment_df['district'].nunique())
            if 'state' in self.enrolment_df.columns:
                stats['unique_states'] = int(self.enrolment_df['state'].nunique())
        
        if self.biometric_df is not None:
            stats['total_biometric_updates'] = int(len(self.biometric_df))
        
        if self.demographic_df is not None:
            stats['total_demographic_updates'] = int(len(self.demographic_df))
        
        return stats
    
    def run_complete_analysis(self):
        """Run the complete ML pipeline"""
        print("\n" + "="*60)
        print("🚀 Starting Aadhaar Inclusion Gap Analysis")
        print("="*60 + "\n")
        
        self.load_all_data()
        self.clean_data()
        
        print("\n🔍 Running ML Analysis...")
        
        # Generate all insights
        insights = self.generate_insights()
        predictions = self.forecast_district_trends('biometric')
        anomalies = self.detect_anomalies()
        gaps = self.identify_inclusion_gaps()
        recommendations = self.generate_recommendations()
        stats = self.get_summary_statistics()
        
        # Time series data (convert timestamps to strings for JSON)
        time_series = {}
        if self.biometric_df is not None and 'date' in self.biometric_df.columns:
            bio_ts = self.biometric_df.groupby('date')[['bio_age_5_17', 'bio_age_17_']].sum()
            bio_ts['total'] = bio_ts.sum(axis=1)
            bio_ts_reset = bio_ts.reset_index()
            bio_ts_reset['date'] = bio_ts_reset['date'].dt.strftime('%Y-%m-%d')
            time_series['biometric'] = bio_ts_reset.to_dict('records')
        
        if self.enrolment_df is not None and 'date' in self.enrolment_df.columns:
            enrol_ts = self.enrolment_df.groupby('date')[['age_0_5', 'age_5_17', 'age_18_greater']].sum()
            enrol_ts['total'] = enrol_ts.sum(axis=1)
            enrol_ts_reset = enrol_ts.reset_index()
            enrol_ts_reset['date'] = enrol_ts_reset['date'].dt.strftime('%Y-%m-%d')
            time_series['enrolment'] = enrol_ts_reset.to_dict('records')
        
        # Update global cache
        INSIGHTS_CACHE.update({
            'last_updated': datetime.now().isoformat(),
            'insights': insights,
            'predictions': predictions[:20],  # Top 20
            'anomalies': anomalies,
            'inclusion_gaps': gaps,
            'recommendations': recommendations,
            'statistics': stats,
            'time_series': time_series
        })
        
        print(f"\n✅ Analysis Complete!")
        print(f"   - {len(insights)} insights generated")
        print(f"   - {len(predictions)} district predictions")
        print(f"   - {len(anomalies)} anomalies detected")
        print(f"   - {len(gaps)} inclusion gaps identified")
        print(f"   - {len(recommendations)} recommendations")
        print("\n" + "="*60 + "\n")


# Initialize and run analysis on startup
pipeline = None

@app.on_event("startup")
async def startup_event():
    """Run ML analysis when API starts"""
    global pipeline
    pipeline = AadhaarMLPipeline(data_path='./data')
    try:
        pipeline.run_complete_analysis()
    except Exception as e:
        print(f"⚠️  Error during analysis: {e}")
        print("API will still start, but with no data")


# API Endpoints

@app.get("/")
async def root():
    return {
        "message": "Aadhaar Inclusion Gap Analytics API",
        "status": "active",
        "last_updated": INSIGHTS_CACHE.get('last_updated'),
        "endpoints": {
            "insights": "/api/insights",
            "predictions": "/api/predictions",
            "anomalies": "/api/anomalies",
            "gaps": "/api/gaps",
            "recommendations": "/api/recommendations",
            "statistics": "/api/statistics",
            "time_series": "/api/time-series",
            "dashboard": "/api/dashboard"
        }
    }


@app.get("/api/insights")
async def get_insights():
    """Get all generated insights"""
    return JSONResponse(INSIGHTS_CACHE.get('insights', []))


@app.get("/api/predictions")
async def get_predictions():
    """Get district-wise predictions"""
    return JSONResponse(INSIGHTS_CACHE.get('predictions', []))


@app.get("/api/anomalies")
async def get_anomalies():
    """Get detected anomalies"""
    return JSONResponse(INSIGHTS_CACHE.get('anomalies', []))


@app.get("/api/gaps")
async def get_gaps():
    """Get identified inclusion gaps"""
    return JSONResponse(INSIGHTS_CACHE.get('inclusion_gaps', []))


@app.get("/api/recommendations")
async def get_recommendations():
    """Get policy recommendations"""
    return JSONResponse(INSIGHTS_CACHE.get('recommendations', []))


@app.get("/api/statistics")
async def get_statistics():
    """Get summary statistics"""
    return JSONResponse(INSIGHTS_CACHE.get('statistics', {}))


@app.get("/api/time-series")
async def get_time_series():
    """Get time series data"""
    return JSONResponse(INSIGHTS_CACHE.get('time_series', {}))


@app.get("/api/dashboard")
async def get_dashboard_data():
    """Get all data for dashboard in one call"""
    return JSONResponse({
        'last_updated': INSIGHTS_CACHE.get('last_updated'),
        'statistics': INSIGHTS_CACHE.get('statistics', {}),
        'insights': INSIGHTS_CACHE.get('insights', [])[:5],  # Top 5
        'predictions': INSIGHTS_CACHE.get('predictions', [])[:10],  # Top 10
        'anomalies': INSIGHTS_CACHE.get('anomalies', [])[:5],
        'gaps': INSIGHTS_CACHE.get('inclusion_gaps', [])[:5],
        'recommendations': INSIGHTS_CACHE.get('recommendations', []),
        'time_series': INSIGHTS_CACHE.get('time_series', {})
    })


@app.post("/api/refresh")
async def refresh_analysis():
    """Manually trigger re-analysis"""
    global pipeline
    if pipeline is None:
        raise HTTPException(status_code=500, detail="Pipeline not initialized")
    
    try:
        pipeline.run_complete_analysis()
        return JSONResponse({
            'status': 'success',
            'message': 'Analysis refreshed successfully',
            'timestamp': INSIGHTS_CACHE.get('last_updated')
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)