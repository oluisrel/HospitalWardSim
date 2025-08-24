# src/analysis.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import argparse
import numpy as np
from fpdf import FPDF
from collections import defaultdict
import re

class PDF(FPDF):
    """ Custom PDF class with a dynamic header. """
    def __init__(self, orientation='L', unit='mm', format='A4', phase_title=''):
        super().__init__(orientation, unit, format)
        self.phase_title = phase_title

    def header(self):
        self.set_font('Arial', 'B', 12)
        # --- FIX: Use the dynamic phase title ---
        self.cell(0, 10, self.phase_title, 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, title, 0, 1, 'L')
        self.ln(5)
        
    def chapter_body(self, data, headers):
        self.set_font('Arial', '', 10)
        col_widths = [40] + [28] * (len(headers) - 1)
        for i, header in enumerate(headers):
            self.cell(col_widths[i], 10, header, 1, 0, 'C')
        self.ln()
        for row in data:
            for i, item in enumerate(row):
                self.cell(col_widths[i], 10, str(item), 1)
            self.ln()

def analyze_results(batch_folder):
    """
    Loads and processes detailed simulation results to generate a comprehensive
    analysis report.
    """
    print(f"--- Starting Enhanced Analysis for Batch: {batch_folder} ---")
    
    # --- FIX: Extract phase number and title from folder path ---
    phase_num_match = re.search(r'phase_(\d+)', batch_folder)
    phase_num = phase_num_match.group(1) if phase_num_match else 'Unknown'
    
    # Determine the title based on the phase and folder name
    if 'stress_test' in batch_folder:
        analysis_title = f"Phase {phase_num}: High-Stress Test Analysis"
    elif 'fuzzy_baseline' in batch_folder:
        analysis_title = f"Phase {phase_num}: Fuzzy Logic Baseline Analysis"
    else:
        analysis_title = f"Phase {phase_num}: Baseline Analysis"

    pdf_header_title = f"{analysis_title} Report"

    all_wait_times = []
    all_positions = defaultdict(list)

    print("Aggregating data from all runs...")
    layouts = sorted([d for d in os.listdir(batch_folder) if os.path.isdir(os.path.join(batch_folder, d))])
    for layout in layouts:
        layout_path = os.path.join(batch_folder, layout)
        runs = [r for r in os.listdir(layout_path) if os.path.isdir(os.path.join(layout_path, r))]
        
        for run in runs:
            run_path = os.path.join(layout_path, run)
            
            tasks_file = os.path.join(run_path, "completed_tasks.csv")
            if os.path.exists(tasks_file):
                tasks_df = pd.read_csv(tasks_file)
                tasks_df['wait_time'] = tasks_df['completion_step'] - tasks_df['creation_step']
                for _, row in tasks_df.iterrows():
                    all_wait_times.append({'Layout': layout, 'WaitTime': row['wait_time']})

            model_file = os.path.join(run_path, "model_data.csv")
            if os.path.exists(model_file):
                model_df = pd.read_csv(model_file)
                positions_series = model_df['NursePositions'].apply(eval)
                for pos_list in positions_series:
                    all_positions[layout].extend(pos_list)

    wait_time_df = pd.DataFrame(all_wait_times)

    print("Generating visualizations...")
    
    summary_stats = wait_time_df.groupby('Layout')['WaitTime'].describe().round(2)
    summary_csv_path = os.path.join(batch_folder, "summary_statistics.csv")
    summary_stats.to_csv(summary_csv_path)
    print(f"Summary statistics saved to: {summary_csv_path}")

    plt.figure(figsize=(20, 12))
    sns.boxplot(x='Layout', y='WaitTime', data=wait_time_df, hue='Layout', palette="plasma", legend=False)
    plt.title('Distribution of Patient Task Wait Times by Ward Layout', fontsize=16, fontweight='bold')
    plt.xlabel('Ward Layout', fontsize=12)
    plt.ylabel('Wait Time (Simulation Steps)', fontsize=12)
    wait_time_svg_path = os.path.join(batch_folder, "wait_time_distribution.svg")
    wait_time_png_path = os.path.join(batch_folder, "wait_time_distribution.png")
    plt.savefig(wait_time_svg_path, format='svg')
    plt.savefig(wait_time_png_path, dpi=300)
    plt.close()
    print(f"Wait time plot saved to: {wait_time_svg_path} (and .png)")

    heatmap_png_paths = {}
    for layout, positions in all_positions.items():
        if not positions: continue
        
        max_x = max(p[0] for p in positions) + 1
        max_y = max(p[1] for p in positions) + 1
        heatmap_data = np.zeros((max_y, max_x))
        for x, y in positions:
            heatmap_data[y, x] += 1
        
        plt.figure(figsize=(20, 12))
        sns.heatmap(np.flipud(heatmap_data), cmap="inferno", cbar=True)
        plt.title(f'Nurse Fatigue Hotspot Map: {layout} Layout', fontsize=16, fontweight='bold')
        plt.xlabel('Ward X-Coordinate')
        plt.ylabel('Ward Y-Coordinate')
        svg_path = os.path.join(batch_folder, f"fatigue_heatmap_{layout}.svg")
        png_path = os.path.join(batch_folder, f"fatigue_heatmap_{layout}.png")
        plt.savefig(svg_path, format='svg')
        plt.savefig(png_path, dpi=300)
        plt.close()
        heatmap_png_paths[layout] = png_path
        print(f"Heatmap for {layout} saved to: {svg_path} (and .png)")

    print("Generating consolidated PDF report...")
    pdf = PDF(orientation='L', phase_title=pdf_header_title)
    
    pdf.add_page()
    pdf.chapter_title('Summary Statistics: Patient Wait Time (in simulation steps)')
    headers = ['Layout'] + list(summary_stats.columns)
    data = [list(row) for row in summary_stats.itertuples()]
    pdf.chapter_body(data, headers)
    
    pdf.add_page()
    pdf.chapter_title('Patient Task Wait Time Distribution')
    pdf.image(wait_time_png_path, x=10, y=None, w=277)

    for layout in layouts:
        if layout in heatmap_png_paths:
            pdf.add_page()
            pdf.chapter_title(f'Nurse Fatigue Hotspot Map: {layout} Layout')
            pdf.image(heatmap_png_paths[layout], x=10, y=None, w=277)

    report_pdf_path = os.path.join(batch_folder, "enhanced_analysis_report.pdf")
    pdf.output(report_pdf_path)
    print(f"Enhanced PDF report saved to: {report_pdf_path}")

    os.remove(wait_time_png_path)
    for path in heatmap_png_paths.values():
        os.remove(path)

    print("--- Enhanced Analysis Complete ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run enhanced analysis of the Hospital Ward Simulation.")
    parser.add_argument("batch_folder", type=str, help="Path to the batch run folder containing layout subfolders.")
    args = parser.parse_args()
    analyze_results(args.batch_folder)
