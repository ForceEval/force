"""
Main Summarization Pipeline
Author: Rayed Fahmi
Date: 2026-03-02

This pipeline loads datasets, samples posts, and summarizes them using Ollama LLMs.
"""
import argparse
import os
import sys
import time
import tiktoken
from typing import TypedDict, Dict, List, Optional
from langgraph.graph import StateGraph, END

from src.summary.dataset_loader import DatasetLoader
from src.summary.llm_handler import OpenAILLMHandler
from src.summary.output_handler import OutputHandler
from src.evaluation.evaluation import SummaryEvaluationPipeline
from config import DEFAULT_GENERATION_CONFIG, DEFAULT_PIPELINE_CONFIG, DEFAULT_MODEL_CONFIG, DEFAULT_THRESHOLD_CONFIG

class GraphState(TypedDict):
    """Represents the state of our summarization workflow"""
    articles: List[str]
    source_text: str
    reference: str
    dynamic_max_words: int
    attempt: int
    max_retries: int
    current_summary: str
    improvement_context: str
    passed_all_checks: bool
    feedback_logs: Dict[str, dict]
    total_prompt_tokens: int
    total_completion_tokens: int
    total_time: float
    best_result: dict
    initial_passed_checks: Optional[bool]
    initial_result: dict
    force_score: float
    domain_profile: dict
    initial_metrics: dict
    score_history: List[float]
    is_converged: bool

class SummarizationPipeline:
    """Main pipeline for document summarization"""

    def __init__(self, config: dict, gen_config=DEFAULT_GENERATION_CONFIG):
        """
        Initialize the pipeline

        Args:
            config: Configuration dictionary with pipeline parameters
        """
        self.config = config
        self.gen_config = gen_config
        self.prompt = self._load_prompt()

        self.dataset_loader = DatasetLoader(
            config['dataset'],
            self.gen_config.supported_datasets,
            config['random_seed'],
            domain_filter=config.get('domain')
        )

        if not config.get('evaluate_only'):
            self.llm_handler = OpenAILLMHandler(
                model_name=config['llm_model'],
                temperature=config['temperature'],
                max_tokens=config['max_tokens'],
                base_url=self.gen_config.openai_base_url,
                timeout_get=self.gen_config.api_timeout_get,
                timeout_post=self.gen_config.api_timeout_post,
                is_reasoning=config.get('is_reasoning', self.gen_config.default_is_reasoning),
                prompt_technique=config.get('prompt_technique', self.gen_config.default_prompt_technique),
                seed=config.get('random_seed')
            )
        else:
            self.llm_handler = None

        self.output_handler = OutputHandler(
            output_dir=self.gen_config.output_dir
        )

    def _load_prompt(self) -> str:
        """Load prompt from the appropriate text file based on the selected technique"""
        # 1. Get the requested technique (defaults to 'basic')
        technique = self.config.get('prompt_technique', self.gen_config.default_prompt_technique)
        
        # 2. Get the correct file path from the config dictionary
        prompt_file = self.gen_config.prompt_techniques.get(technique)

        if not prompt_file or not os.path.exists(prompt_file):
            print(f"⚠ Warning: {prompt_file} not found. Using fallback prompt.")
            return self.gen_config.fallback_prompt

        with open(prompt_file, 'r', encoding='utf-8') as f:
            prompt = f.read().strip()

        print(f"✓ Loaded '{technique}' prompt from {prompt_file}")
        print(f"  Prompt preview: {prompt[:100]}...")
        return prompt
    
    def _build_dynamic_source(self, articles: List[str], improvement_context: str, output_words: int) -> str:
        """Dynamically selects sources to fit strictly within the context window"""
        tokenizer = tiktoken.get_encoding("cl100k_base")
        
        # Total context window specified in config (num_ctx)
        total_context = self.config['max_tokens']
        
        # 1. Output Tokens Reservation
        # Chain of Density requires multiple drafts (draft1, dens1, dens2, final), 
        # plus analysis and potential <think> reasoning tags. 
        # We reserve roughly 6-7 tokens per expected final word to be safe.
        reserved_output_tokens = int(output_words * 7) + 500 
        
        # 2. Prompt Template Tokens
        from jinja2 import Template
        template = Template(self.prompt)
        empty_prompt = template.render(
            sources="", 
            max_word_count=output_words, 
            improvement_context=""
        )
        base_prompt_tokens = len(tokenizer.encode(empty_prompt))
        
        # 3. Improvement Context Tokens
        improvement_tokens = len(tokenizer.encode(improvement_context)) if improvement_context else 0
        
        # 4. Calculate Available Tokens for the Sources
        available_source_tokens = total_context - reserved_output_tokens - base_prompt_tokens - improvement_tokens
        
        # Failsafe if the context is critically low
        if available_source_tokens <= 0:
            print(f"  ⚠ Warning: Context window too small. Truncating first article heavily.")
            safe_budget = max(100, total_context // 4)
            return tokenizer.decode(tokenizer.encode(articles[0])[:safe_budget])

        selected_articles = []
        current_tokens = 0
        
        # 5. Pack articles until we hit the token ceiling
        for art in articles:
            art_tokens = len(tokenizer.encode(art))
            # +5 for newline characters when joining
            if current_tokens + art_tokens + 5 <= available_source_tokens:
                selected_articles.append(art)
                current_tokens += art_tokens + 5
            elif len(selected_articles) == 0:
                # If even the first article doesn't fit, truncate it exactly to the available space
                print(f"  ⚠ Warning: First article exceeds context. Truncating.")
                truncated = tokenizer.decode(tokenizer.encode(art)[:available_source_tokens])
                selected_articles.append(truncated)
                break
            else:
                # We reached capacity; drop remaining articles
                print(f"  ℹ Dropped {len(articles) - len(selected_articles)} articles to fit context window.")
                break

        return "\n\n".join(selected_articles)

    def run(self):
        """Execute the complete pipeline"""
        if self.config.get('evaluate_only'):
            return self.run_evaluation_only()

        print("\n" + "=" * 80)
        print("SUMMARIZATION & EVALUATION PIPELINE")
        print("=" * 80)

        # Step 1: Load dataset
        print("\n[Step 1/4] Loading dataset...")
        dataset = self.dataset_loader.load_dataset()

        # Step 2: Sample posts
        print("\n[Step 2/4] Sampling posts...")
        sampled_posts = self.dataset_loader.sample_posts(
            dataset, 
            self.config['num_posts']
        )

        if not sampled_posts:
            print("❌ Error: No posts sampled. Exiting.")
            return None
        
        print("\n[Step 3/4] Intelligent Summarization Loop...")
        evaluator = SummaryEvaluationPipeline(enable_telemetry=False)
        results = []
        max_retries = self.config.get('max_retries', DEFAULT_PIPELINE_CONFIG.resummarization.max_retries)
        
        dataset_name = self.config['dataset'].lower()
        from config import DATASET_DOMAIN_MAPPING, DOMAIN_PROFILES

        if self.config.get('domain') and self.config['domain'] in DOMAIN_PROFILES:
            domain_key = self.config['domain']
            print(f"  ℹ Using explicitly requested domain profile: {domain_key}")
        else:
            domain_key = DATASET_DOMAIN_MAPPING.get(dataset_name, 'generic')
            print(f"  ℹ Using mapped domain profile: {domain_key}")

        domain_profile = DOMAIN_PROFILES[domain_key]

        # 1. Define the Generator Node
        def generate_node(state: GraphState) -> GraphState:
            print(f"  Attempt {state['attempt'] + 1}...")

            # Make a copy of the profile so we don't permanently mutate the global config
            current_profile = state['domain_profile'].copy()

            # THE FIX: If this is a retry, drop the temperature to 0.0 to force strict analytical compliance
            if state['attempt'] > 0:
                current_profile['temperature'] = 0.0 
                print("  ⚙️ Lowering temperature to 0.0 for strict revision...")

            # Pass the domain profile to the summarize function
            final_summary, raw_resp, t_taken, p_tokens, c_tokens = self.llm_handler.summarize(
                self.prompt, 
                state['source_text'], 
                state['dynamic_max_words'], 
                state['improvement_context'],
                current_profile
            )
            
            # Update state with generation metrics
            state['current_summary'] = final_summary
            state['total_prompt_tokens'] += p_tokens
            state['total_completion_tokens'] += c_tokens
            state['total_time'] += t_taken
            state['attempt'] += 1
            return state

        # 2. Define the Evaluator Node
        def evaluate_node(state: GraphState) -> GraphState:
            summary = state['current_summary']
            source = state['source_text']
            reference = state['reference']
            current_profile = state['domain_profile']
            
            # --- NEW: Fetch Pipeline Config and define a default skipped evaluation ---
            from config import DEFAULT_PIPELINE_CONFIG
            p_config = DEFAULT_PIPELINE_CONFIG
            
            def skipped_eval(name):
                return {'score': 0.0, 'passed': True, 'actionable_feedback': f'{name} evaluation disabled in config.'}
            
            # Run the specific Prometheus Judge prompts CONDITIONALLY
            rel_eval = evaluator.textual_evaluator.evaluate_with_judge(summary, source, 'relevance', domain_profile) if p_config.enable_relevance else skipped_eval('Relevance')
            coh_eval = evaluator.textual_evaluator.evaluate_with_judge(summary, source, 'coherence', domain_profile) if p_config.enable_coherence else skipped_eval('Coherence')
            fact_eval = evaluator.textual_evaluator.evaluate_with_judge(summary, source, 'factual_consistency', domain_profile) if p_config.enable_factual_consistency else skipped_eval('Factual Consistency')
            fluency_eval = evaluator.textual_evaluator.evaluate_with_judge(summary, source, 'fluency', domain_profile) if p_config.enable_fluency else skipped_eval('Fluency')

            # Calculate force score dynamically based on ENABLED metrics with equal weighting
            force_score = 0.0
            active_metrics_count = 0

            if p_config.enable_factual_consistency:
                force_score += fact_eval['score']
                active_metrics_count += 1
            if p_config.enable_relevance:
                force_score += rel_eval['score']
                active_metrics_count += 1
            if p_config.enable_coherence:
                force_score += coh_eval['score']
                active_metrics_count += 1
            if p_config.enable_fluency:
                force_score += fluency_eval['score']
                active_metrics_count += 1
                
            # Average the scores by dividing by the number of active dimensions (equal weights)
            if active_metrics_count > 0:
                force_score = force_score / active_metrics_count
                
            state['force_score'] = force_score

            # Track history for convergence
            if 'score_history' not in state:
                state['score_history'] = []
            state['score_history'].append(force_score)

            if state['attempt'] == 1:
                state['initial_metrics'] = {
                    'factual_consistency': fact_eval['score'],
                    'relevance': rel_eval['score'],
                    'fluency': fluency_eval['score'], 
                    'coherence': coh_eval['score'], # Added missing coherence
                    'force_score': force_score
                }

                state['initial_result'] = {
                    'summary': summary,
                    'force_score': force_score,
                    'factual_consistency_score': fact_eval['score'],
                    'relevance_score': rel_eval['score'],
                    'coherence_score': coh_eval['score'],
                    'fluency_score': fluency_eval['score'],
                }
            
            # 1. Build Feedback Logs using DIMENSION-SPECIFIC thresholds
            feedbacks = {}
            if p_config.enable_factual_consistency and not fact_eval['passed']: 
                feedbacks['factual_consistency'] = fact_eval
            if p_config.enable_relevance and not rel_eval['passed']: 
                feedbacks['relevance'] = rel_eval
            if p_config.enable_coherence and not coh_eval['passed']: 
                feedbacks['coherence'] = coh_eval
            if p_config.enable_fluency and not fluency_eval['passed']: 
                feedbacks['fluency'] = fluency_eval
         
            # 2. Check if the overall force score also passed
            force_passed = force_score >= DEFAULT_THRESHOLD_CONFIG.min_force_score

            # 3. Require BOTH no individual failures AND a passing force score to exit the loop
            state['passed_all_checks'] = force_passed and (len(feedbacks) == 0)
            state['feedback_logs'] = feedbacks
            
            # Record initial checks dynamically
            if state.get('initial_passed_checks') is None:
                state['initial_passed_checks'] = state['passed_all_checks']
            
            # Build improvement context for the next loop if it failed
            if not state['passed_all_checks']:
                print(f"  ✗ Failed checks. Issues: {list(feedbacks.keys())}")
                state['improvement_context'] = self.llm_handler.build_improvement_context(
                    feedbacks, previous_draft=summary
                )
            else:
                print("  ✓ Passed all checks!")

            # Only update best_result if this attempt is strictly better, or if it's the first attempt
            is_best_so_far = True
            if state.get('best_result') and 'force_score' in state['best_result']:
                if force_score <= state['best_result']['force_score']:
                    is_best_so_far = False

            if is_best_so_far:
                state['best_result'] = {
                    'source': source,
                    'reference': reference,
                    'summary': summary,
                    'time_taken': state['total_time'],
                    'total_attempts': state['attempt'],
                    'prompt_tokens': state['total_prompt_tokens'],
                    'completion_tokens': state['total_completion_tokens'],
                    'total_tokens': state['total_prompt_tokens'] + state['total_completion_tokens'],
                    'initial_passed_checks': state['initial_passed_checks'],
                    'improvement_context_used': state['attempt'] > 1,
                    'passed_all_checks': state['passed_all_checks'],

                    'delta_factual_consistency': fact_eval['score'] - state['initial_metrics']['factual_consistency'],
                    'delta_relevance': rel_eval['score'] - state['initial_metrics']['relevance'],
                    'delta_fluency': fluency_eval['score'] - state['initial_metrics']['fluency'],
                    'delta_coherence': coh_eval['score'] - state['initial_metrics']['coherence'],
                    'delta_force': force_score - state['initial_metrics']['force_score'],
                    
                    # Scores and Feedback
                    'relevance_score': rel_eval['score'],
                    'relevance_feedback': rel_eval.get('actionable_feedback', ''),
                    'coherence_score': coh_eval['score'],
                    'coherence_feedback': coh_eval.get('actionable_feedback', ''),
                    'factual_consistency_score': fact_eval['score'],
                    'factual_consistency_feedback': fact_eval.get('actionable_feedback', ''),
                    'fluency_score': fluency_eval['score'],
                    'fluency_feedback': fluency_eval.get('actionable_feedback', ''),
                    'force_score': force_score,
                    
                    'failure_reasons': list(feedbacks.keys()) if not state['passed_all_checks'] else [],
                    'system_id': self.config['llm_model']
                }
            return state

        # 3. Define the Router
        def route_evaluation(state: GraphState):
            if state['passed_all_checks']:
                print("  ✓ Perfect score achieved. Ending loop.")
                return END
                
            if state['attempt'] > state['max_retries']:
                print("  ⚠ Reached max retries. Ending loop.")
                return END
            
            history = state.get('score_history', [])
            threshold = DEFAULT_PIPELINE_CONFIG.resummarization.convergence_threshold
            
            if len(history) >= 2:
                current_score = history[-1]
                previous_score = history[-2]
                delta = current_score - previous_score
                
                # Stop if the score drops
                if delta < 0:
                    print(f"  🛑 Score degraded (Delta: {delta:.3f}). Stopping early to prevent worse drafts.")
                    state['is_converged'] = True
                    return END
                
                # Stop if it plateaus (small positive change)
                if delta <= threshold:
                    print(f"  🛑 Scores converged (Delta: {delta:.3f} <= {threshold}). Stopping early.")
                    state['is_converged'] = True
                    return END

            return "generator"

        # 4. Compile the LangGraph
        workflow = StateGraph(GraphState)
        workflow.add_node("generator", generate_node)
        workflow.add_node("evaluator", evaluate_node)
        
        workflow.set_entry_point("generator")
        workflow.add_edge("generator", "evaluator")
        workflow.add_conditional_edges("evaluator", route_evaluation)
        
        app = workflow.compile()

        # Iterate through posts using the Graph
        for i, post in enumerate(sampled_posts, 1):
            print(f"\nProcessing post {i}/{len(sampled_posts)}...")
            raw_source_text = post['source']

            if self.config.get('domain') and self.config['domain'] in DOMAIN_PROFILES:
                domain_key = self.config['domain']
            else:
                # Check if the post has an origin dataset (used by UniSumEval)
                post_origin = post.get('original_dataset', dataset_name).lower()
                domain_key = DATASET_DOMAIN_MAPPING.get(post_origin, 'generic')
            
            current_domain_profile = DOMAIN_PROFILES[domain_key]
            print(f"  ℹ Applied domain profile: {domain_key}")
            
            try:                
                # Map datasets to their specific multi-document delimiters
                dataset_delimiters = {
                    'multi-news': "|||||",
                    'wcep-10': "</s>",  # ccdv/WCEP-10 default concatenation token
                }
                
                # Identify datasets that are strictly single-document
                single_doc_datasets = [
                    'cnndm', 'meqsum', 'govreport',
                    'wikihow', 'squality', 'tweetsum',
                    'dialogsum', 'qmsum', 'samsum'
                ]
                
                # Check if it's in the list OR if it's one of the UniSumEval datasets
                if dataset_name in single_doc_datasets or dataset_name.startswith('unisumeval'):
                    # Do not split single-document datasets
                    articles = [raw_source_text.strip()]
                else:
                    # Attempt to split multi-document datasets
                    delimiter = dataset_delimiters.get(dataset_name)
                    
                    if delimiter and delimiter in raw_source_text:
                        articles = [art.strip() for art in raw_source_text.split(delimiter) if art.strip()]
                    else:
                        # Fallback to double newlines for other multi-doc datasets
                        # Only keep chunks that have a meaningful amount of words (>15)
                        articles = [art.strip() for art in raw_source_text.split('\n\n') if len(art.split()) > 15]
                        
                # Fallback to original text if splitting results in an empty list
                if not articles:
                    articles = [raw_source_text] 

                # Define the formatted text using the cleaned articles
                formatted_source_text = "\n\n".join(articles)

                # Calculate dynamic max_word_count based on the smallest article
                word_counts = [len(article.split()) for article in articles]
                min_article_words = min(word_counts)
                
                # Set dynamic max words (cap it at the smallest article's length)
                user_max_words = self.config.get('max_word_count', 750)
                dynamic_max_words = min(user_max_words, min_article_words)
                
                # Build the source text exactly ONCE here.
                initial_source = self._build_dynamic_source(
                    articles, 
                    "",  # Empty improvement context on attempt 1
                    dynamic_max_words
                )
                
                initial_state = GraphState(
                    articles=articles,
                    source_text=initial_source, # Use the stable source
                    reference=post.get('reference', ''),
                    dynamic_max_words=dynamic_max_words,
                    attempt=0,
                    max_retries=max_retries,
                    current_summary="",
                    improvement_context="",
                    passed_all_checks=False,
                    feedback_logs={},
                    total_prompt_tokens=0,
                    total_completion_tokens=0,
                    total_time=0.0,
                    best_result={},
                    initial_passed_checks=None,
                    initial_result={},
                    force_score=0.0,
                    domain_profile=current_domain_profile,
                    initial_metrics={}
                )

                try:
                    # Run the LangGraph application
                    final_state = app.invoke(initial_state)
                    
                    best_res = final_state['best_result']
                    initial_res = final_state.get('initial_result', {})
                    
                    # Merge initial data into the final dictionary
                    best_res['initial_summary'] = initial_res.get('summary', '')
                    best_res['initial_composite_score'] = initial_res.get('composite_score', '')
                    best_res['initial_factual_consistency_score'] = initial_res.get('factual_consistency_score', '')
                    best_res['initial_relevance_score'] = initial_res.get('relevance_score', '')
                    best_res['initial_coherence_score'] = initial_res.get('coherence_score', '')
                    best_res['initial_fluency_score'] = initial_res.get('fluency_score', '')
                    
                    results.append(best_res)
                    
                except Exception as e:
                    print(f"  ❌ Error processing post {i}: {str(e)}")
                    results.append({'source': formatted_source_text, 'summary': f"ERROR: {str(e)}", 'passed_all_checks': False})

            # CATCH EXCEPTION TO PREVENT CRASHING
            except Exception as e:
                print(f"  ❌ Error processing post {i}: {str(e)}")
                # Append a failed placeholder so the pipeline records the failure and moves on
                results.append({
                    'source': raw_source_text,
                    'reference': post.get('reference', ''),
                    'summary': f"PIPELINE ERROR: {str(e)}",
                    'passed_all_checks': False,
                    'failure_reasons': [f"pipeline_fatal_error: {str(e)}"],
                    'system_id': self.config['llm_model']
                })
                continue

        # Step 4: Save results
        print("\n[Step 4/4] Saving results to CSV...")
        
        # Extract the actual temperature that was used for this domain run
        actual_temp = domain_profile.get("temperature", self.config.get('temperature', 0.3))

        additional_info = {
            'temperature': actual_temp,
            'random_seed': self.config['random_seed'],
            'dataset': self.config['dataset'],
            'num_posts': self.config['num_posts']
        }

        output_path = self.output_handler.save_to_csv(
            results,
            self.config['llm_model'],
            self.config['max_tokens'],
            additional_info
        )

        self.output_handler.generate_analytical_tables(results, self.config, output_path)

        print("\n" + "=" * 80)
        print("✓ PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"Output file: {output_path}")

        return output_path
    
    def run_evaluation_only(self):
        """Execute only the evaluation phase on human-annotated references"""
        print("\n" + "=" * 80)
        print("EVALUATION ONLY PIPELINE (HUMAN REFERENCES)")
        print("=" * 80)

        # Step 1: Load dataset
        print("\n[Step 1/3] Loading dataset...")
        dataset = self.dataset_loader.load_dataset()

        # Step 2: Sample posts
        print("\n[Step 2/3] Sampling posts...")
        sampled_posts = self.dataset_loader.sample_posts(
            dataset, 
            self.config['num_posts']
        )

        if not sampled_posts:
            print("❌ Error: No posts sampled. Exiting.")
            return None
        
        print("\n[Step 3/3] Evaluating Human Annotated Summaries...")
        evaluator = SummaryEvaluationPipeline(enable_telemetry=False)
        results = []
        
        dataset_name = self.config['dataset'].lower()
        from config import DATASET_DOMAIN_MAPPING, DOMAIN_PROFILES
        domain_key = DATASET_DOMAIN_MAPPING.get(dataset_name, 'generic')
        domain_profile = DOMAIN_PROFILES[domain_key]

        # Iterate through posts
        for i, post in enumerate(sampled_posts, 1):
            print(f"\nProcessing post {i}/{len(sampled_posts)}...")
            source_text = post['source']
            reference_summary = post['reference']
            ai_summary = post.get('summary', '')  # <-- Extract AI-generated summary

            if not ai_summary or str(ai_summary).strip() == "":
                print(f"  ⚠ Skipping post {i}: No AI summary found in the dataset.")
                continue

            start_time = time.time()

            if self.config.get('domain') and self.config['domain'] in DOMAIN_PROFILES:
                domain_key = self.config['domain']
            else:
                # Check if the post has an origin dataset (used by UniSumEval)
                post_origin = post.get('original_dataset', dataset_name).lower()
                domain_key = DATASET_DOMAIN_MAPPING.get(post_origin, 'generic')
            
            current_domain_profile = DOMAIN_PROFILES[domain_key]
            print(f"  ℹ Applied domain profile: {domain_key}")
            
            try:                
                # --- NEW: Fetch Pipeline Config and define a default skipped evaluation ---
                from config import DEFAULT_PIPELINE_CONFIG
                p_config = DEFAULT_PIPELINE_CONFIG
                
                def skipped_eval(name):
                    return {'score': 0.0, 'passed': True, 'actionable_feedback': f'{name} evaluation disabled in config.'}
                
                # Run the specific Prometheus Judge prompts CONDITIONALLY against the REFERENCE summary
                rel_eval = evaluator.textual_evaluator.evaluate_with_judge(ai_summary, source_text, 'relevance', domain_profile) if p_config.enable_relevance else skipped_eval('Relevance')
                coh_eval = evaluator.textual_evaluator.evaluate_with_judge(ai_summary, source_text, 'coherence', domain_profile) if p_config.enable_coherence else skipped_eval('Coherence')
                fact_eval = evaluator.textual_evaluator.evaluate_with_judge(ai_summary, source_text, 'factual_consistency', domain_profile) if p_config.enable_factual_consistency else skipped_eval('Factual Consistency')
                fluency_eval = evaluator.textual_evaluator.evaluate_with_judge(ai_summary, source_text, 'fluency', domain_profile) if p_config.enable_fluency else skipped_eval('Fluency')
                
                # Calculate force score dynamically based on ENABLED metrics with equal weighting
                force_score = 0.0
                active_metrics_count = 0

                if p_config.enable_factual_consistency:
                    force_score += fact_eval['score']
                    active_metrics_count += 1
                if p_config.enable_relevance:
                    force_score += rel_eval['score']
                    active_metrics_count += 1
                if p_config.enable_coherence:
                    force_score += coh_eval['score']
                    active_metrics_count += 1
                if p_config.enable_fluency:
                    force_score += fluency_eval['score']
                    active_metrics_count += 1
                    
                # Average the scores by dividing by the number of active dimensions (equal weights)
                if active_metrics_count > 0:
                    force_score = force_score / active_metrics_count

                feedbacks = {}
                if p_config.enable_relevance and not rel_eval['passed']: feedbacks['relevance'] = rel_eval
                if p_config.enable_coherence and not coh_eval['passed']: feedbacks['coherence'] = coh_eval
                if p_config.enable_factual_consistency and not fact_eval['passed']: feedbacks['factual_consistency'] = fact_eval
                if p_config.enable_fluency and not fluency_eval['passed']: feedbacks['fluency'] = fluency_eval

                passed_all_checks = len(feedbacks) == 0

                time_taken = time.time() - start_time

                human_scores = post.get('human_scores', {})

                # Save metrics to state
                results.append({
                    'source': source_text,
                    'reference': reference_summary,
                    # --- CHANGED: Map the AI summary instead of duplicating the reference ---
                    'summary': ai_summary, 
                    'time_taken': time_taken,
                    'total_attempts': 1,
                    'prompt_tokens': 0,
                    'completion_tokens': 0,
                    'total_tokens': 0,
                    'initial_passed_checks': passed_all_checks,
                    'improvement_context_used': False,
                    'passed_all_checks': passed_all_checks,

                    # Human Scores
                    'human_consistency_score': human_scores.get('consistency', ''),
                    'human_fluency_score': human_scores.get('fluency', ''),
                    'human_relevance_score': human_scores.get('relevance', ''),
                    'human_coherence_score': human_scores.get('coherence', ''),

                    'baseline_scores': post.get('baseline_scores', {}),
                    
                    # Scores and Feedback
                    'relevance_score': rel_eval['score'],
                    'relevance_feedback': rel_eval.get('actionable_feedback', ''),
                    'coherence_score': coh_eval['score'],
                    'coherence_feedback': coh_eval.get('actionable_feedback', ''),
                    'factual_consistency_score': fact_eval['score'],
                    'factual_consistency_feedback': fact_eval.get('actionable_feedback', ''),
                    'fluency_score': fluency_eval['score'],
                    'fluency_feedback': fluency_eval.get('actionable_feedback', ''),
                    'force_score': force_score,
                    'domain_profile': current_domain_profile,
                    
                    'failure_reasons': list(feedbacks.keys()) if not passed_all_checks else [],

                    'system_id': post.get('system_id', 'human_reference'),
                })
                print(f"  ✓ Evaluation complete. force Score: {force_score:.2f}")

            except Exception as e:
                print(f"  ❌ Error processing post {i}: {str(e)}")
                results.append({
                    'source': source_text,
                    'reference': reference_summary,
                    'summary': f"EVALUATION ERROR: {str(e)}",
                    'passed_all_checks': False,
                    'failure_reasons': [f"evaluation_error: {str(e)}"],
                    'system_id': post.get('system_id', 'human_reference')
                })
                continue

        # Step 4: Save results
        print("\n[Step 4/4] Saving results to CSV...")
        additional_info = {
            'mode': 'evaluate_only',
            'random_seed': self.config['random_seed'],
            'dataset': self.config['dataset'],
            'num_posts': self.config['num_posts']
        }

        # Passing "human_annotation" as the model name so your files are labeled correctly
        output_path = self.output_handler.save_to_csv(
            results,
            "ai_generated_eval",
            0, # Max tokens not applicable
            additional_info
        )

        self.output_handler.generate_analytical_tables(results, self.config, output_path)

        print("\n" + "=" * 80)
        print("✓ EVALUATION PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"Output file: {output_path}")

        return output_path


def main():
    """Main entry point with CLI argument parsing"""
    gen_config = DEFAULT_GENERATION_CONFIG
    parser = argparse.ArgumentParser(
        description="Summarization Pipeline using Ollama LLMs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --num_posts 10 --model llama2 --dataset cnndm
  python main.py --num_posts 5 --model mistral --temperature 0.5 --max_tokens 256 --dataset xsum --seed 123
  python main.py --help

Supported datasets:
  multi-news, wcep-10, cnndm, xsum, wikihow, pubmed, arxiv, billsum, booksum

Note: Make sure Ollama is running (ollama serve) and your model is pulled (ollama pull <model>)
        """
    )

    # Required arguments

    parser.add_argument('--num_posts', type=int, required=True,
                        help='Number of posts to sample and summarize')

    parser.add_argument('--model', '--llm', dest='llm_model', type=str, required=False,
                        help='Model name (e.g., llama2, mistral, codellama)')

    parser.add_argument('--dataset', type=str, required=True,
                        choices=[
                            'cnndm', 'summeval', 'dialsummeval'
                        ],
                        help='Dataset to use for sampling')

    # Optional arguments
    parser.add_argument('--seed', '--random_seed', dest='random_seed', type=int, default=gen_config.default_seed,
                        help='Random seed for reproducibility (default: 42)')
    
    parser.add_argument('--prompt_technique', type=str, default=gen_config.default_prompt_technique,
                        choices=['basic'],
                        help='Prompting technique to use (default: basic)')

    parser.add_argument('--temperature', type=float, default=0.3,
                        help='LLM temperature (0.0-1.0, default: 0.3)')

    parser.add_argument('--max_tokens', type=int, default=gen_config.default_max_tokens,
                        help='Maximum tokens for LLM generation (default: 512)')
    
    parser.add_argument('--reasoning', action='store_true',
                        help='Specify if the model is a reasoning model (outputs <think> tags). Default is False.')

    parser.add_argument('--evaluate_only', action='store_true',
                        help='Skip generation and strictly evaluate the human-annotated reference summaries from the dataset.')
    
    parser.add_argument('--domain', type=str, default=None,
                        choices=['news', 'daily_life_casual'],
                        help='Explicitly set the domain profile to use (e.g., news, medical_literature, meeting). Overrides default mapping.')

    args = parser.parse_args()

    # FIX: Add "and not args.llm_model" to prevent a crash on standard generation runs
    if not args.evaluate_only and not args.llm_model:
        parser.error("The --model argument is REQUIRED unless you are running in --evaluate_only mode.")
        
    # FIX: Provide a safe string placeholder so 'None' doesn't break downstream dictionary access
    if args.evaluate_only and not args.llm_model:
        args.llm_model = "evaluation_only_placeholder"

    # Create configuration dictionary
    config = {
        'num_posts': args.num_posts,
        'random_seed': args.random_seed,
        'llm_model': args.llm_model,
        'temperature': args.temperature,
        'max_tokens': args.max_tokens,
        'dataset': args.dataset,
        'domain': args.domain,
        'prompt_technique': args.prompt_technique,
        'max_retries': DEFAULT_PIPELINE_CONFIG.resummarization.max_retries,
        'is_reasoning': args.reasoning,
        'evaluate_only': args.evaluate_only,
        'judge_model_used': DEFAULT_MODEL_CONFIG.judge_model
    }

    # Print configuration
    print("\nPipeline Configuration:")
    print("-" * 40)
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("-" * 40)

    # Run pipeline
    try:
        pipeline = SummarizationPipeline(config)
        pipeline.run()
    except KeyboardInterrupt:
        print("\n\n⚠ Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
