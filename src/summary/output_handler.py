"""
Output handler module for saving results to CSV
"""
import csv
import os
from datetime import datetime
from typing import List, Dict

import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr, kendalltau

class OutputHandler:
    """Handles saving results to CSV format"""

    def __init__(self, output_dir: str = "outputs"):
        """
        Initialize output handler

        Args:
            output_dir: Directory to save output files
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def save_to_csv(self, results: List[Dict], model_name: str, 
                    max_tokens: int, additional_info: Dict = None) -> str:
        """
        Save results to CSV file

        Args:
            results: List of result dictionaries
            model_name: Name of the LLM model used
            max_tokens: Max tokens parameter used
            additional_info: Additional metadata to include

        Returns:
            Path to saved CSV file
        """
        # Clean model name for filename
        clean_model_name = model_name.replace(':', '_').replace('/', '_')
        
        # Generate timestamp in YYYYMMDD_HHMMSS format
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Append timestamp to the filename
        filename = f"{clean_model_name}_{max_tokens}_{timestamp}.csv"
        filepath = os.path.join(self.output_dir, filename)

        # Prepare CSV headers
        headers = [
            'post_id', 'summarized_post', 'source_content', 'reference_summary',
            'time_taken_seconds', 'prompt_tokens', 'completion_tokens', 'total_tokens',
            'total_attempts', 'initial_passed_checks', 'final_passed_checks', 'improvement_context_used',
            
            'human_consistency_score', 'human_fluency_score', 'human_relevance_score', 'human_coherence_score',

            'system_id',

            'initial_force_score', 'initial_factual_consistency_score', 
            'initial_relevance_score', 'initial_coherence_score', 
            'initial_fluency_score',

            # --- ALL AVAILABLE BASELINE SCORE HEADERS ---
            'baseline_rouge_1_f', 'baseline_rouge_2_f', 'baseline_rouge_l_f',
            'baseline_rouge_we_1_f', 'baseline_rouge_we_2_f', 'baseline_rouge_we_3_f',
            'baseline_bert_score_f1', 'baseline_bleu', 'baseline_meteor', 'baseline_chrf',
            'baseline_mover_score', 'baseline_cider', 'baseline_s3_pyr', 'baseline_s3_resp', 'baseline_sms',

            # Scores and feedback metrics grouped together
            'factual_consistency_score', 'factual_consistency_feedback',
            'relevance_score', 'relevance_feedback', 
            'coherence_score', 'coherence_feedback',
            'fluency_score', 'fluency_feedback',
            'force_score',
            
            'failure_reasons'
        ]

        print(f"\nSaving results to: {filepath}")

        with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=headers)
            writer.writeheader()

            for i, result in enumerate(results, 1):
                fail_reasons = result.get('failure_reasons', [])

                # PREVENT EXCEL ROW BREAKING: Enforce 32,000 character limit per cell
                source_content = str(result.get('source', ''))
                if len(source_content) > 32000:
                    source_content = source_content[:32000] + "\n\n...[TRUNCATED DUE TO EXCEL 32K CHARACTER LIMIT]..."
                
                reference_summary = str(result.get('reference', ''))
                if len(reference_summary) > 32000:
                    reference_summary = reference_summary[:32000] + "\n\n...[TRUNCATED DUE TO EXCEL 32K CHARACTER LIMIT]..."

                summarized_post = str(result.get('summary', ''))
                if len(summarized_post) > 32000:
                    summarized_post = summarized_post[:32000] + "\n\n...[TRUNCATED DUE TO EXCEL 32K CHARACTER LIMIT]..."

                initial_summary = str(result.get('initial_summary', ''))
                if len(initial_summary) > 32000:
                    initial_summary = initial_summary[:32000] + "\n\n...[TRUNCATED DUE TO EXCEL 32K CHARACTER LIMIT]..."

                baseline = result.get('baseline_scores', {})

                row = {
                    # Summary Data
                    'post_id': i,
                    'summarized_post': summarized_post,
                    'source_content': source_content,
                    'reference_summary': reference_summary,
                    'time_taken_seconds': f"{result.get('time_taken', 0):.4f}",
                    'prompt_tokens': result.get('prompt_tokens', 0),
                    'completion_tokens': result.get('completion_tokens', 0),
                    'total_tokens': result.get('total_tokens', 0),
                    'total_attempts': result.get('total_attempts', 1),
                    'initial_passed_checks': result.get('initial_passed_checks', 'N/A'),
                    'final_passed_checks': result.get('passed_all_checks', 'N/A'),
                    'improvement_context_used': result.get('improvement_context_used', False),

                    'human_consistency_score': result.get('human_consistency_score', ''),
                    'human_fluency_score': result.get('human_fluency_score', ''),
                    'human_relevance_score': result.get('human_relevance_score', ''),
                    'human_coherence_score': result.get('human_coherence_score', ''),

                    'system_id': result.get('system_id', 'human_reference'),

                    'initial_force_score': f"{result.get('initial_force_score', 0):.4f}" if result.get('initial_force_score') not in ['', None] else '',
                    'initial_factual_consistency_score': f"{result.get('initial_factual_consistency_score', 0):.4f}" if result.get('initial_factual_consistency_score') not in ['', None] else '',
                    'initial_relevance_score': f"{result.get('initial_relevance_score', 0):.4f}" if result.get('initial_relevance_score') not in ['', None] else '',
                    'initial_coherence_score': f"{result.get('initial_coherence_score', 0):.4f}" if result.get('initial_coherence_score') not in ['', None] else '',
                    'initial_fluency_score': f"{result.get('initial_fluency_score', 0):.4f}" if result.get('initial_fluency_score') not in ['', None] else '',

                    # --- MAP BASELINE SCORES TO COLUMNS ---
                    'baseline_rouge_1_f': baseline.get('rouge_1_f', ''),
                    'baseline_rouge_2_f': baseline.get('rouge_2_f', ''),
                    'baseline_rouge_l_f': baseline.get('rouge_l_f', ''),
                    'baseline_rouge_we_1_f': baseline.get('rouge_we_1_f', ''),
                    'baseline_rouge_we_2_f': baseline.get('rouge_we_2_f', ''),
                    'baseline_rouge_we_3_f': baseline.get('rouge_we_3_f', ''),
                    'baseline_bert_score_f1': baseline.get('bert_score_f1', ''),
                    'baseline_bleu': baseline.get('bleu', ''),
                    'baseline_meteor': baseline.get('meteor', ''),
                    'baseline_chrf': baseline.get('chrf', ''),
                    'baseline_mover_score': baseline.get('mover_score', ''),
                    'baseline_cider': baseline.get('cider', ''),
                    'baseline_s3_pyr': baseline.get('s3_pyr', ''),
                    'baseline_s3_resp': baseline.get('s3_resp', ''),
                    'baseline_sms': baseline.get('sms', ''),

                    'force_score': f"{result.get('force_score', 0):.4f}" if result.get('force_score') is not None else '',
                    
                    # Evaluation Metrics & Feedback                    
                    'factual_consistency_score': f"{result.get('factual_consistency_score', 0):.4f}" if result.get('factual_consistency_score') is not None else '',
                    'factual_consistency_feedback': result.get('factual_consistency_feedback', ''),
                    
                    'relevance_score': f"{result.get('relevance_score', 0):.4f}" if result.get('relevance_score') is not None else '',
                    'relevance_feedback': result.get('relevance_feedback', ''),
                    
                    'coherence_score': f"{result.get('coherence_score', 0):.4f}" if result.get('coherence_score') is not None else '',
                    'coherence_feedback': result.get('coherence_feedback', ''),
                    
                    'fluency_score': f"{result.get('fluency_score', 0):.4f}" if result.get('fluency_score') is not None else '',
                    'fluency_feedback': result.get('fluency_feedback', ''),

                    # Overall Status
                    'failure_reasons': "; ".join(fail_reasons) if fail_reasons else 'None'
                }
                writer.writerow(row)

        # Also save metadata file
        self._save_metadata(filepath, model_name, max_tokens, additional_info, results)

        print(f"✓ CSV saved successfully: {filepath}")
        print(f"  Total records: {len(results)}")

        return filepath

    def _save_metadata(self, csv_filepath: str, model_name: str, 
                      max_tokens: int, additional_info: Dict, results: List[Dict]):
        """Save metadata file alongside CSV"""
        metadata_path = csv_filepath.replace('.csv', '_metadata.txt')

        total_time = sum(r.get('time_taken', 0) for r in results)
        avg_time = total_time / len(results) if results else 0

        # Calculate aggregate token metrics
        total_prompt_tokens = sum(r.get('prompt_tokens', 0) for r in results)
        total_comp_tokens = sum(r.get('completion_tokens', 0) for r in results)
        total_tokens = sum(r.get('total_tokens', 0) for r in results)

        with open(metadata_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("SUMMARIZATION PIPELINE METADATA\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"CSV File: {os.path.basename(csv_filepath)}\n\n")

            f.write("Model Configuration:\n")
            f.write(f"  Model: {model_name}\n")
            f.write(f"  Max Tokens: {max_tokens}\n")

            if additional_info:
                f.write(f"  Temperature: {additional_info.get('temperature', 'N/A')}\n")
                f.write(f"  Random Seed: {additional_info.get('random_seed', 'N/A')}\n")
                f.write(f"  Dataset: {additional_info.get('dataset', 'N/A')}\n")
                f.write(f"  Number of Posts: {additional_info.get('num_posts', 'N/A')}\n")

            f.write("\nPerformance Statistics:\n")
            f.write(f"  Total Posts: {len(results)}\n")
            f.write(f"  Total Time: {total_time:.2f} seconds\n")

            f.write(f"  Total Prompt Tokens: {total_prompt_tokens}\n")
            f.write(f"  Total Completion Tokens: {total_comp_tokens}\n")
            f.write(f"  Total Tokens: {total_tokens}\n")

            f.write(f"  Average Time per Post: {avg_time:.2f} seconds\n")
            f.write(f"  Min Time: {min(r.get('time_taken', 0) for r in results):.2f} seconds\n")
            f.write(f"  Max Time: {max(r.get('time_taken', 0) for r in results):.2f} seconds\n")

        print(f"✓ Metadata saved: {metadata_path}")

    def generate_analytical_tables(self, results: List[Dict], config_args: Dict, raw_filepath: str):
        """Generates the specific CSV files mapped to the presentation tables."""
        if not results:
            return
        
        # --- FIX: Flatten the nested baseline_scores dictionary so Pandas can map the columns ---
        for row in results:
            baseline = row.get('baseline_scores', {})
            if isinstance(baseline, dict):
                row['baseline_rouge_1_f'] = baseline.get('rouge_1_f')
                row['baseline_rouge_2_f'] = baseline.get('rouge_2_f')
                row['baseline_rouge_l_f'] = baseline.get('rouge_l_f')
                row['baseline_rouge_we_1_f'] = baseline.get('rouge_we_1_f')
                row['baseline_rouge_we_2_f'] = baseline.get('rouge_we_2_f')
                row['baseline_rouge_we_3_f'] = baseline.get('rouge_we_3_f')
                row['baseline_bert_score_f1'] = baseline.get('bert_score_f1')
                row['baseline_bleu'] = baseline.get('bleu')
                row['baseline_meteor'] = baseline.get('meteor')
                row['baseline_chrf'] = baseline.get('chrf')
                row['baseline_mover_score'] = baseline.get('mover_score')
                row['baseline_cider'] = baseline.get('cider')
                row['baseline_s3_pyr'] = baseline.get('s3_pyr')
                row['baseline_s3_resp'] = baseline.get('s3_resp')
                row['baseline_sms'] = baseline.get('sms')
            
        df = pd.DataFrame(results)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = config_args.get('llm_model', 'unknown')
        dataset_name = config_args.get('dataset', 'unknown')
        prompt_strat = config_args.get('prompt_technique', 'basic')

        # Check if we are in evaluate-only mode
        is_evaluate_only = config_args.get('evaluate_only', False)

        # ---------------------------------------------------------
        # Table 2: Evaluator Performance
        # ---------------------------------------------------------
        if is_evaluate_only:
            # ── Helper: compute stats for one (human_col, eval_col) pair ────────────
            def _corr_stats(df, human_col, eval_col):
                subset = df[[human_col, eval_col]].copy()
                subset[human_col] = pd.to_numeric(subset[human_col], errors='coerce')
                subset[eval_col]  = pd.to_numeric(subset[eval_col],  errors='coerce')
                subset = subset.dropna()

                if len(subset) < 3:
                    return "N/A", "N/A", "N/A", "N/A", "N/A"

                h = subset[human_col].values
                e = subset[eval_col].values

                # --- PREVENTS BLANK OUTPUTS ON CONSTANT SCORES ---
                if np.std(h) == 0 or np.std(e) == 0:
                    return "0.0000 (Constant)", "0.0000 (Constant)", "0.0000 (Constant)", "N/A", "N/A"

                pr, _        = pearsonr(h, e)
                sr, sp_val   = spearmanr(h, e)
                tau, tau_val = kendalltau(h, e)
                
                return round(pr, 4), round(sr, 4), round(tau, 4), f"{sp_val:.3e}", f"{tau_val:.3e}"

            # ── Helper: system-level Spearman ───────────────────────────────────────
            def _system_corr(df, human_col, eval_col, system_col='system_id'):
                subset = df[[human_col, eval_col, system_col]].copy()
                subset[human_col] = pd.to_numeric(subset[human_col], errors='coerce')
                subset[eval_col]  = pd.to_numeric(subset[eval_col],  errors='coerce')
                subset = subset.dropna()

                if subset.empty or system_col not in subset.columns:
                    return "N/A"

                sys_df = subset.groupby(system_col).agg(
                    human_mean=(human_col, 'mean'),
                    eval_mean=(eval_col,  'mean')
                ).reset_index()

                if len(sys_df) < 3:
                    return "N/A (< 3 systems)"

                # --- NEW: Catch Constant Inputs at the system level ---
                h_vals = sys_df['human_mean'].values
                e_vals = sys_df['eval_mean'].values
                if np.std(h_vals) == 0 or np.std(e_vals) == 0:
                    return "N/A (Constant)"

                # --- CALCULATE KENDALL TAU INSTEAD OF SPEARMAN ---
                tau, _ = kendalltau(h_vals, e_vals)
                return round(tau, 4)

            # ── Map each evaluator to the right human column ────────────────────────
            # Note: Dataset completeness is mapped to human_relevance_score. 
            # Conciseness is mapped to human_fluency_score.
            EVALUATOR_MAP = [
                # (Evaluator Type, Evaluator Name, human_col, eval_col)

                ("FORCE", "Factual Consistency", "human_consistency_score", "factual_consistency_score"),
                ("FORCE", "Relevance", "human_relevance_score", "relevance_score"),
                ("FORCE", "Fluency", "human_fluency_score", "fluency_score"),
                ("FORCE", "Coherence", "human_coherence_score", "coherence_score"),

                # === BASELINES COMPARED TO HUMAN RELEVANCE ===
                ("Baseline", "ROUGE-1 F1 (Relevance)", "human_relevance_score", "baseline_rouge_1_f"),
                ("Baseline", "ROUGE-2 F1 (Relevance)", "human_relevance_score", "baseline_rouge_2_f"),
                ("Baseline", "ROUGE-L F1 (Relevance)", "human_relevance_score", "baseline_rouge_l_f"),
                ("Baseline", "ROUGE-WE-1 F1 (Relevance)", "human_relevance_score", "baseline_rouge_we_1_f"),
                ("Baseline", "ROUGE-WE-2 F1 (Relevance)", "human_relevance_score", "baseline_rouge_we_2_f"),
                ("Baseline", "ROUGE-WE-3 F1 (Relevance)", "human_relevance_score", "baseline_rouge_we_3_f"),
                ("Baseline", "BERTScore F1 (Relevance)", "human_relevance_score", "baseline_bert_score_f1"),
                ("Baseline", "MoverScore (Relevance)", "human_relevance_score", "baseline_mover_score"),
                ("Baseline", "BLEU (Relevance)", "human_relevance_score", "baseline_bleu"),
                ("Baseline", "METEOR (Relevance)", "human_relevance_score", "baseline_meteor"),
                ("Baseline", "chrF (Relevance)", "human_relevance_score", "baseline_chrf"),
                ("Baseline", "CIDEr (Relevance)", "human_relevance_score", "baseline_cider"),
                ("Baseline", "S3 (Pyr) (Relevance)", "human_relevance_score", "baseline_s3_pyr"),
                ("Baseline", "S3 (Resp) (Relevance)", "human_relevance_score", "baseline_s3_resp"),
                ("Baseline", "SMS (Relevance)", "human_relevance_score", "baseline_sms"),

                # === BASELINES COMPARED TO HUMAN CONSISTENCY (FACTUALITY) ===
                ("Baseline", "ROUGE-1 F1 (Factual Consistency)", "human_consistency_score", "baseline_rouge_1_f"),
                ("Baseline", "BERTScore F1 (Factual Consistency)", "human_consistency_score", "baseline_bert_score_f1"),

                # === BASELINES COMPARED TO HUMAN FLUENCY & COHERENCE ===
                ("Baseline", "BERTScore F1 (Fluency)", "human_fluency_score", "baseline_bert_score_f1"),
                ("Baseline", "BERTScore F1 (Coherence)", "human_coherence_score", "baseline_bert_score_f1"),
            ]

            table2_rows = []
            for etype, ename, h_col, e_col in EVALUATOR_MAP:
                if h_col and e_col and h_col in df.columns and e_col in df.columns:
                    # Unpack all 5 returned values
                    pr, sr, tau, sr_pv, tau_pv = _corr_stats(df, h_col, e_col)
                    sys_corr = _system_corr(df, h_col, e_col)
                else:
                    pr = sr = tau = sr_pv = tau_pv = sys_corr = "N/A"

                table2_rows.append({
                    "Evaluator Type":              etype,
                    "Evaluator Name / Dimension":  ename,
                    "Summary-level Pearson":       pr,
                    "Summary-level Spearman":      sr,
                    "Summary-level Kendall Tau":   tau,
                    "System-level Rank Correlation": sys_corr,
                    "p-value (Spearman)":          sr_pv,
                    "p-value (Kendall Tau)":       tau_pv
                })

            pd.DataFrame(table2_rows).to_csv(
                os.path.join(self.output_dir, f"Table2_Evaluator_Perf_{timestamp}.csv"),
                index=False
            )


        if not is_evaluate_only:
            # ---------------------------------------------------------
            # Summarizer Performance Across Dimensions
            # ---------------------------------------------------------
            performance_data = {
                "Model Type": ["LLM"],
                "Summarizer Model": [model_name],
                "Factual Consistency (%)": [df['factual_consistency_score'].astype(float).mean() * 100],
                "Relevance (%)": [df['relevance_score'].astype(float).mean() * 100],
                "Coherence (%)": [df['coherence_score'].astype(float).mean() * 100],
                "Fluency (%)": [df['fluency_score'].astype(float).mean() * 100],
                "FORCE Score": [df['force_score'].astype(float).mean() * 100], 
                "Score (Avg)": [df['force_score'].astype(float).mean()],
            }
            pd.DataFrame(performance_data).to_csv(os.path.join(self.output_dir, f"Summarizer_Perf_{timestamp}.csv"), index=False)

            # ---------------------------------------------------------
            # Re-Summarization Loop
            # ---------------------------------------------------------
            if 'delta_factual_consistency' in df.columns:
                
                # Safely convert to numeric, turning errors/blanks into NaN, then fill with 0
                f_delta = pd.to_numeric(df['delta_factual_consistency'], errors='coerce').fillna(0.0)
                r_delta = pd.to_numeric(df['delta_relevance'], errors='coerce').fillna(0.0)
                c_delta = pd.to_numeric(df['delta_coherence'], errors='coerce').fillna(0.0)
                flu_delta = pd.to_numeric(df['delta_fluency'], errors='coerce').fillna(0.0)
                comp_delta = pd.to_numeric(df['delta_force'], errors='coerce').fillna(0.0)
                attempts = pd.to_numeric(df['total_attempts'], errors='coerce').fillna(1.0)

                res_data = {
                    "Summarizer": [model_name],
                    "Δ Factual Consistency": [f_delta.mean() * 100],
                    "Δ Relevance": [r_delta.mean() * 100],
                    "Δ Coherence": [c_delta.mean() * 100],
                    "Δ Fluency": [flu_delta.mean() * 100],
                    "ΔFORCE Score": [comp_delta.mean() * 100],
                    "Avg Iterations to Converge": [attempts.mean()]
                }
                pd.DataFrame(res_data).to_csv(os.path.join(self.output_dir, f"Resummarization_{timestamp}.csv"), index=False)