#!/usr/bin/env python3
"""
SpaceX Launch Data Dashboard

This Dash application provides an interactive dashboard for analyzing SpaceX launch data,
including launch success rates, landing success rates, and machine learning predictions.
"""

import dash
from dash import dcc, html, Input, Output, callback
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import requests
import json
from datetime import datetime
import dash_bootstrap_components as dbc

# Initialize the Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

# Sample data (in a real application, this would be loaded from a database or API)
def load_spacex_data():
    """
    Load SpaceX launch data from API or local file
    """
    try:
        # Try to load from API first
        response = requests.get("https://api.spacexdata.com/v4/launches")
        if response.status_code == 200:
            launches = response.json()
            # Process the data (simplified version)
            data = []
            for launch in launches:
                if launch.get('cores') and len(launch['cores']) > 0:
                    core = launch['cores'][0]
                    data.append({
                        'flight_number': launch.get('flight_number'),
                        'mission_name': launch.get('name'),
                        'launch_date': launch.get('date_utc', '')[:10] if launch.get('date_utc') else '',
                        'launch_success': launch.get('success', False),
                        'landing_attempt': core.get('landing_attempt', False),
                        'landing_success': core.get('landing_success', False),
                        'landing_type': core.get('landing_type', ''),
                        'reused': core.get('reused', False),
                        'rocket_id': launch.get('rocket', ''),
                        'launchpad_id': launch.get('launchpad', ''),
                        'payload_mass': launch.get('payloads', [{}])[0].get('mass_kg', 0) if launch.get('payloads') else 0,
                        'orbit': launch.get('payloads', [{}])[0].get('orbit', '') if launch.get('payloads') else ''
                    })
            return pd.DataFrame(data)
    except:
        pass
    
    # Fallback to sample data
    return pd.DataFrame({
        'flight_number': range(1, 201),
        'mission_name': [f'Mission {i}' for i in range(1, 201)],
        'launch_date': pd.date_range('2010-01-01', periods=200, freq='M'),
        'launch_success': np.random.choice([True, False], 200, p=[0.9, 0.1]),
        'landing_attempt': np.random.choice([True, False], 200, p=[0.7, 0.3]),
        'landing_success': np.random.choice([True, False], 200, p=[0.8, 0.2]),
        'landing_type': np.random.choice(['ASDS', 'RTLS', 'Ocean'], 200, p=[0.5, 0.3, 0.2]),
        'reused': np.random.choice([True, False], 200, p=[0.4, 0.6]),
        'rocket_id': np.random.choice(['falcon9', 'falcon_heavy'], 200, p=[0.8, 0.2]),
        'launchpad_id': np.random.choice(['ksc_lc_39a', 'ccafs_slc_40', 'vafb_slc_4e'], 200),
        'payload_mass': np.random.normal(5000, 2000, 200),
        'orbit': np.random.choice(['LEO', 'GTO', 'ISS', 'PO'], 200, p=[0.4, 0.3, 0.2, 0.1])
    })

# Load data
df = load_spacex_data()

# Convert launch_date to datetime
df['launch_date'] = pd.to_datetime(df['launch_date'])
df['year'] = df['launch_date'].dt.year

# Calculate success rates
launch_success_rate = df['launch_success'].mean()
landing_attempts = df[df['landing_attempt'] == True]
landing_success_rate = landing_attempts['landing_success'].mean() if len(landing_attempts) > 0 else 0

# App layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("🚀 SpaceX Launch Data Dashboard", 
                   className="text-center mb-4"),
            html.P("Interactive analysis of SpaceX launch and landing success rates",
                   className="text-center text-muted mb-4")
        ])
    ]),
    
    # Key Metrics Cards
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(f"{launch_success_rate:.1%}", className="card-title text-success"),
                    html.P("Launch Success Rate", className="card-text")
                ])
            ], className="text-center")
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(f"{landing_success_rate:.1%}", className="card-title text-info"),
                    html.P("Landing Success Rate", className="card-text")
                ])
            ], className="text-center")
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(f"{len(df)}", className="card-title text-primary"),
                    html.P("Total Launches", className="card-text")
                ])
            ], className="text-center")
        ], width=3),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(f"{df['reused'].sum()}", className="card-title text-warning"),
                    html.P("Reused Cores", className="card-text")
                ])
            ], className="text-center")
        ], width=3)
    ], className="mb-4"),
    
    # Filters
    dbc.Row([
        dbc.Col([
            html.Label("Select Year Range:"),
            dcc.RangeSlider(
                id='year-slider',
                min=df['year'].min(),
                max=df['year'].max(),
                value=[df['year'].min(), df['year'].max()],
                marks={str(year): str(year) for year in range(df['year'].min(), df['year'].max()+1, 2)},
                step=1
            )
        ], width=6),
        dbc.Col([
            html.Label("Select Rocket Type:"),
            dcc.Dropdown(
                id='rocket-dropdown',
                options=[{'label': 'All', 'value': 'All'}] + 
                        [{'label': rocket, 'value': rocket} for rocket in df['rocket_id'].unique()],
                value='All',
                clearable=False
            )
        ], width=6)
    ], className="mb-4"),
    
    # Charts
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='launch-success-timeline')
        ], width=6),
        dbc.Col([
            dcc.Graph(id='landing-success-timeline')
        ], width=6)
    ], className="mb-4"),
    
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='payload-mass-distribution')
        ], width=6),
        dbc.Col([
            dcc.Graph(id='orbit-distribution')
        ], width=6)
    ], className="mb-4"),
    
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='reuse-analysis')
        ], width=12)
    ], className="mb-4"),
    
    # Data Table
    dbc.Row([
        dbc.Col([
            html.H4("Launch Data Table"),
            html.Div(id='data-table')
        ], width=12)
    ])
], fluid=True)

# Callbacks
@app.callback(
    [Output('launch-success-timeline', 'figure'),
     Output('landing-success-timeline', 'figure'),
     Output('payload-mass-distribution', 'figure'),
     Output('orbit-distribution', 'figure'),
     Output('reuse-analysis', 'figure'),
     Output('data-table', 'children')],
    [Input('year-slider', 'value'),
     Input('rocket-dropdown', 'value')]
)
def update_charts(year_range, rocket_type):
    # Filter data based on inputs
    filtered_df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]
    
    if rocket_type != 'All':
        filtered_df = filtered_df[filtered_df['rocket_id'] == rocket_type]
    
    # Launch Success Timeline
    launch_timeline = filtered_df.groupby('year')['launch_success'].mean().reset_index()
    fig1 = px.line(launch_timeline, x='year', y='launch_success', 
                   title='Launch Success Rate Over Time',
                   labels={'launch_success': 'Success Rate', 'year': 'Year'})
    fig1.update_layout(yaxis_tickformat='.1%')
    
    # Landing Success Timeline
    landing_attempts = filtered_df[filtered_df['landing_attempt'] == True]
    if len(landing_attempts) > 0:
        landing_timeline = landing_attempts.groupby('year')['landing_success'].mean().reset_index()
        fig2 = px.line(landing_timeline, x='year', y='landing_success',
                       title='Landing Success Rate Over Time',
                       labels={'landing_success': 'Success Rate', 'year': 'Year'})
        fig2.update_layout(yaxis_tickformat='.1%')
    else:
        fig2 = go.Figure()
        fig2.add_annotation(text="No landing attempts in selected period", 
                           xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    
    # Payload Mass Distribution
    fig3 = px.histogram(filtered_df, x='payload_mass', nbins=20,
                        title='Payload Mass Distribution',
                        labels={'payload_mass': 'Payload Mass (kg)', 'count': 'Number of Launches'})
    
    # Orbit Distribution
    orbit_counts = filtered_df['orbit'].value_counts()
    fig4 = px.pie(values=orbit_counts.values, names=orbit_counts.index,
                  title='Launch Orbit Distribution')
    
    # Reuse Analysis
    reuse_analysis = filtered_df.groupby(['year', 'reused'])['landing_success'].mean().reset_index()
    fig5 = px.bar(reuse_analysis, x='year', y='landing_success', color='reused',
                  title='Landing Success Rate: Reused vs New Cores',
                  labels={'landing_success': 'Success Rate', 'year': 'Year'})
    fig5.update_layout(yaxis_tickformat='.1%')
    
    # Data Table
    table_data = filtered_df[['flight_number', 'mission_name', 'launch_date', 
                             'launch_success', 'landing_success', 'reused']].head(20)
    table = dbc.Table.from_dataframe(table_data, striped=True, bordered=True, hover=True)
    
    return fig1, fig2, fig3, fig4, fig5, table

if __name__ == '__main__':
    app.run_server(debug=True, host='0.0.0.0', port=8050)
