"""
Dataset loader module for various summarization datasets
"""
import random
from typing import List, Dict, Tuple, Optional, Union
from datasets import load_dataset

class DatasetLoader:
    """Handles loading and sampling from various summarization datasets"""

    SUPPORTED_DATASETS = {
        "multi_news": {"path": "multi_news", "config": None},
        "cnndm": {"path": "cnn_dailymail", "config": "3.0.0"},
        "wikihow": {"path": "gursi26/wikihow-cleaned", "config": None},
        "govreport": {"path": "ccdv/govreport-summarization", "config": None},
        "meqsum": {"path": "albertvillanova/meqsum", "config": None},
        "squality": {"path": "pszemraj/SQuALITY-v1.3-flat", "config": None},
        "tweetsum": {"path": "Andyrasika/TweetSumm-tuned", "config": None},
        "dialogsum": {"path": "knkarthick/dialogsum", "config": None},
        "qmsum": {"path": "pszemraj/qmsum-cleaned", "config": None},
        "samsum": {"path": "knkarthick/samsum", "config": None},
        "unisumeval_all": {"path": "json", "config": None},
        "summeval": {"path": "KnutJaegersberg/summeval_pairs", "config": None},
        "dialsummeval": {"path": "json", "config": None}
    }

    def __init__(self, dataset_name: str, supported_datasets: dict, random_seed: int, domain_filter: str = None):
        """
        Initialize dataset loader

        Args:
            dataset_name: Name of the dataset to load
            random_seed: Seed for random sampling
        """
        self.dataset_name = dataset_name.lower()
        self.supported_datasets = self.SUPPORTED_DATASETS
        self.random_seed = random_seed
        self.domain_filter = domain_filter
        random.seed(random_seed)

        if self.dataset_name not in self.supported_datasets:
            raise ValueError(f"Dataset {dataset_name} not supported. "
                           f"Supported: {list(self.supported_datasets.keys())}")

    @staticmethod
    def _safe_score(val) -> Optional[float]:
        """
        Convert a raw dataset value to a single float score.
        """
        if val is None:
            return None

        if isinstance(val, list):
            numeric = []
            for v in val:
                try:
                    numeric.append(float(v))
                except (TypeError, ValueError):
                    pass
            return sum(numeric) / len(numeric) if numeric else None

        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    def load_dataset(self) -> List[Dict]:
        """Load the specified dataset"""
        import os

        if self.dataset_name.startswith('unisumeval'):
            base_url = "https://raw.githubusercontent.com/DISL-Lab/UniSumEval-v1.0/main/data"
            
            # --- NEW: Helper function to accurately map UniSumEval domains ---
            def _is_matching_domain(row, target_domain):
                if not target_domain:
                    return True
                    
                target = target_domain.lower()
                
                # Check all possible keys where UniSumEval might store the dataset/domain name
                possible_identifiers = [
                    str(row.get('source', '')).lower(),
                    str(row.get('domain', '')).lower(),
                    str(row.get('dataset', '')).lower(),
                    str(row.get('task', '')).lower()
                ]
                
                from config import DATASET_DOMAIN_MAPPING
                
                # Broad mapping to catch naming variations in UniSumEval
                robust_mapping = {
                    # Medical variations
                    'meqsum': 'medical_literature',
                    'pubmed': 'medical_literature',
                    'mimic': 'medical_literature',
                    'cochrane': 'medical_literature',
                    'med lit': 'medical_literature',
                    'medical': 'medical_literature',
                    
                    # Booking / Customer Service variations
                    'tweetsum': 'booking_conversations',
                    'tweetsumm': 'booking_conversations',
                    'multiwoz': 'booking_conversations',
                    'booking': 'booking_conversations',
                    
                    # Interviews / Transcripts
                    'qmsum': 'interviews_transcripts',
                    'mediasum': 'interviews_transcripts',
                    'interview': 'interviews_transcripts',
                    
                    # Meetings
                    'samsum': 'meeting',
                    'ami': 'meeting',
                    'icsi': 'meeting',
                    'meetingbank': 'meeting',
                    'meeting': 'meeting'
                }
                
                # Add our standard config mappings to the robust mapping
                for k, v in DATASET_DOMAIN_MAPPING.items():
                    robust_mapping[k.lower()] = v.lower()
                    
                for identifier in possible_identifiers:
                    if not identifier:
                        continue
                    
                    # 1. Check for an exact match
                    if robust_mapping.get(identifier) == target:
                        return True
                        
                    # 2. Check for a substring match (e.g., if identifier is "tweetsumm_eval")
                    for key, mapped_domain in robust_mapping.items():
                        if key in identifier and mapped_domain == target:
                            return True
                            
                return False

            # If the user specifically requests 'unisumeval_all', merge both splits
            if self.dataset_name == 'unisumeval_all':
                print("Loading and merging ALL UniSumEval splits (faithfulness + keyfact) from GitHub...")
                try:
                    import pandas as pd
                    
                    ds_faith = load_dataset("json", data_files=f"{base_url}/unisumeval_faithfulness.jsonl", split="train")
                    ds_keyfact = load_dataset("json", data_files=f"{base_url}/unisumeval_keyfact.jsonl", split="train")
                    
                    df_faith = ds_faith.to_pandas()
                    df_keyfact = ds_keyfact.to_pandas()

                    keyfact_cols = ['uid', 'completeness', 'conciseness']
                    for col in ['machine_evaluation_results_completeness', 'machine_evaluation_results_conciseness']:
                        if col in df_keyfact.columns:
                            keyfact_cols.append(col)

                    df_merged = df_faith.merge(df_keyfact[keyfact_cols], on='uid', how='inner')
                    merged_dataset = df_merged.to_dict('records')

                    # --- UPDATED: Use the helper to filter accurately ---
                    if self.domain_filter:
                        print(f"Filtering UniSumEval dataset for domain: '{self.domain_filter}'...")
                        merged_dataset = [row for row in merged_dataset if _is_matching_domain(row, self.domain_filter)]
                        
                    print(f"✓ Datasets successfully loaded/merged! Total target samples: {len(merged_dataset)}")
                    return merged_dataset
                
                except Exception as e:
                    print(f"Error merging UniSumEval datasets: {e}")
                    raise

        elif self.dataset_name == 'dialsummeval':
            print("Loading DialSummEval from local JSONL...")
            try:
                # Assumes DialSummEval.jsonl is in your working directory
                dataset = load_dataset("json", data_files="data/DialSummEval.jsonl", split="train")
                dataset_records = [record for record in dataset]
                print(f"✓ DialSummEval loaded! Total samples: {len(dataset_records)}")
                return dataset_records
            except Exception as e:
                print(f"Error loading DialSummEval: {e}")
                raise

        # Otherwise, handle single splits
        else:
            # Look up the path and config from the SUPPORTED_DATASETS dictionary
            ds_info = self.supported_datasets[self.dataset_name]
            path = ds_info["path"]
            config = ds_info.get("config")

            print(f"Loading '{self.dataset_name}' from Hugging Face Hub ({path})...")
            
            try:
                # Try loading the 'test' split first (which SummEval uses)
                if config:
                    dataset = load_dataset(path, config, split="test")
                else:
                    dataset = load_dataset(path, split="test")
            except Exception as e:
                print(f"  ⚠ Test split not found ({e}). Falling back to 'train' split...")
                # Fallback to train split if test doesn't exist
                if config:
                    dataset = load_dataset(path, config, split="train")
                else:
                    dataset = load_dataset(path, split="train")
                    
            # Convert the Hugging Face Dataset object into a list of dictionaries
            dataset_records = [record for record in dataset]
            
            print(f"✓ Dataset loaded successfully. Total target samples: {len(dataset_records)}")
            return dataset_records

    def sample_posts(self, dataset, num_posts: int) -> List[Dict]:
        """
        Randomly sample posts from dataset
        """
        if num_posts > len(dataset):
            print(f"Warning: Requested {num_posts} posts but dataset has {len(dataset)}. "
                  f"Sampling all available.")
            num_posts = len(dataset)

        indices = random.sample(range(len(dataset)), num_posts)
        sampled_posts = []

        for idx in indices:
            post = dataset[idx]
            processed_post = self._process_post(post)
            sampled_posts.append(processed_post)

        print(f"Sampled {len(sampled_posts)} posts")
        return sampled_posts

    def _process_post(self, post: Dict) -> Dict:
        """
        Process a raw dataset row into a normalised dict with keys:
            source          – the input document(s)
            reference       – the gold / reference summary
        """
        processed = {'source': '', 'reference': '', 'human_scores': {}}

        # ------------------------------------------------------------------ #
        #  SOURCE + REFERENCE Extraction Mapped to Requested Schemas         #
        # ------------------------------------------------------------------ #
        
        if self.dataset_name == 'multi_news':
            processed['source'] = str(post.get('document', ''))
            processed['reference'] = str(post.get('summary', ''))
            
        elif self.dataset_name == 'cnndm':
            processed['source'] = str(post.get('article', ''))
            processed['reference'] = str(post.get('highlights', ''))
            
        elif self.dataset_name == 'wikihow':
            processed['source'] = str(post.get('text', ''))
            processed['reference'] = str(post.get('summary', ''))
            
        elif self.dataset_name == 'govreport':
            processed['source'] = str(post.get('report', ''))
            processed['reference'] = str(post.get('summary', ''))
            
        elif self.dataset_name == 'squality':
            processed['source'] = str(post.get('document', ''))
            processed['reference'] = str(post.get('response', ''))
            
        elif self.dataset_name == 'meqsum':
            processed['source'] = str(post.get('CHQ', ''))
            processed['reference'] = str(post.get('Summary', ''))
            
        elif self.dataset_name == 'tweetsum':
            raw_text = str(post.get('text', post.get('conversation', '')))
            
            # Extract content strictly between ### Input and ### Response
            if '### Input' in raw_text and '### Response' in raw_text:
                try:
                    # Split at ### Input and take the second half
                    after_input = raw_text.split('### Input')[1]
                    # Split at ### Response and take the first half
                    clean_input = after_input.split('### Response')[0]
                    
                    # Strip any leading colons, dashes, or whitespace
                    processed['source'] = clean_input.lstrip(':\n- ').strip()
                except IndexError:
                    # Fallback just in case the formatting is malformed
                    processed['source'] = raw_text.strip()
            else:
                processed['source'] = raw_text.strip()
                
            processed['reference'] = str(post.get('summary', ''))
            
        elif self.dataset_name in ['dialogsum', 'samsum']:
            processed['source'] = str(post.get('dialogue', ''))
            processed['reference'] = str(post.get('summary', ''))
            
        elif self.dataset_name == 'qmsum':
            processed['source'] = str(post.get('input', ''))
            processed['reference'] = str(post.get('output', ''))

        elif self.dataset_name.startswith('unisumeval'):
            processed['source'] = str(
                post.get('input_context', 
                post.get('source', 
                post.get('document', '')))
            )
            
            processed['reference'] = str(post.get('reference', ''))
            processed['summary'] = str(post.get('summary', ''))

            # --- UPDATED: Resilient mapping for downstream processing ---
            # Check all possible keys for the raw domain/dataset name
            raw_domain = str(post.get('dataset', post.get('source', post.get('domain', '')))).lower()
            
            unisumeval_to_dataset_key = {
                'news': 'cnndm',
                'lifestyle': 'wikihow',
                'booking': 'tweetsum',
                'tweetsumm': 'tweetsum',
                'multiwoz': 'tweetsum',
                'daily life': 'dialogsum',
                'report': 'govreport',
                'med lit': 'meqsum',
                'medical': 'meqsum',
                'pubmed': 'meqsum',
                'mimic': 'meqsum',
                'sci-fi': 'squality',
                'interview': 'qmsum',
                'mediasum': 'qmsum',
                'meeting': 'samsum',
                'ami': 'samsum',
                'meetingbank': 'samsum'
            }
            
            # Find substring match
            mapped_key = None
            for key, val in unisumeval_to_dataset_key.items():
                if key in raw_domain:
                    mapped_key = val
                    break
                    
            if mapped_key:
                processed['original_dataset'] = mapped_key
            else:
                processed['original_dataset'] = raw_domain
            
            # Since the merged dataset has all keys, it will grab all three simultaneously!
            processed['human_scores'] = {
                'consistency': self._safe_score(post.get('faithfulness', post.get('faithfulness_score'))),
                'relevance': self._safe_score(post.get('completeness')),     
                'fluency': self._safe_score(post.get('conciseness')),        
                'coherence': ''  # UniSumEval doesn't explicitly provide a generic coherence score
            }

        elif self.dataset_name == 'summeval':
            # 1. Source Text
            processed['source'] = str(post.get('text', ''))
            
            # 2. Reference Summary (Gold Standard)
            # It's usually a list in this dataset, so we grab the first one
            references = post.get('references', [])
            processed['reference'] = str(references[0] if isinstance(references, list) and references else references)
            
            # 3. AI-Generated Summary
            # As shown in your schema, this is under the 'decoded' key
            processed['summary'] = str(post.get('decoded', ''))

            # 4. Human Expert Annotations
            # The scores are nested inside 'expert_annotations', which is typically a list of dictionaries 
            # (one dict per expert human annotator). We need to extract and average them.
            expert_annots = post.get('expert_annotations', [])
            raw_scores = {'consistency': [], 'relevance': [], 'fluency': [], 'coherence': []}
            
            if isinstance(expert_annots, list):
                for annot in expert_annots:
                    if isinstance(annot, dict):
                        for metric in raw_scores.keys():
                            if metric in annot and annot[metric] is not None:
                                raw_scores[metric].append(float(annot[metric]))
            
            # Helper to safely average the scores
            def avg_score(score_list):
                return sum(score_list) / len(score_list) if score_list else None

            processed['human_scores'] = {
                'consistency': avg_score(raw_scores['consistency']),
                'relevance': avg_score(raw_scores['relevance']),     
                'fluency': avg_score(raw_scores['fluency']),        
                'coherence': avg_score(raw_scores['coherence'])
            }

            # 5. Fetch ALL Baseline Automated Scores from metric_scores_11
            raw_metrics = post.get('metric_scores_11', {})
            
            # Safely parse the JSON if it's stored as a string
            if isinstance(raw_metrics, str):
                import ast
                try:
                    # literal_eval safely parses Python dictionary strings
                    # and won't crash on Python booleans (True/False) or None
                    m11 = ast.literal_eval(raw_metrics)
                except (ValueError, SyntaxError):
                    m11 = {}
            else:
                m11 = raw_metrics if isinstance(raw_metrics, dict) else {}
                
            # Extract nested ROUGE dictionary
            rouge_metrics = m11.get('rouge', {})

            # Extract the available automated scores based on the exact schema
            processed['baseline_scores'] = {
                # Nested ROUGE scores
                'rouge_1_f': rouge_metrics.get('rouge_1_f_score'),
                'rouge_2_f': rouge_metrics.get('rouge_2_f_score'),
                'rouge_l_f': rouge_metrics.get('rouge_l_f_score'),
                
                # Top-level ROUGE WE scores
                'rouge_we_1_f': m11.get('rouge_we_1_f'),
                'rouge_we_2_f': m11.get('rouge_we_2_f'),
                'rouge_we_3_f': m11.get('rouge_we_3_f'),
                
                # Other Top-level metrics
                'bert_score_f1': m11.get('bert_score_f1'),
                'bleu': m11.get('bleu'),
                'meteor': m11.get('meteor'),
                'chrf': m11.get('chrf'),
                'mover_score': m11.get('mover_score'),
                'cider': m11.get('cider'),
                's3_pyr': m11.get('s3_pyr'),
                's3_resp': m11.get('s3_resp'),
                'sms': m11.get('sentence_movers_glove_sms')
            }

            # 6. System/Model ID
            processed['system_id'] = str(post.get('model_id', 'summeval_system'))

        elif self.dataset_name == 'dialsummeval':
            processed['source'] = str(post.get('dialogue', ''))
            processed['summary'] = str(post.get('summary', ''))
            processed['reference'] = '' # DialSummEval snippet doesn't show a gold reference
            
            # Average the human annotations
            annotations = post.get('annotations', [])
            if isinstance(annotations, list) and len(annotations) > 0:
                def avg_score(metric):
                    scores = [a.get(metric) for a in annotations if a.get(metric) is not None]
                    return sum(scores) / len(scores) if scores else None
                processed['human_scores'] = {
                    'consistency': avg_score('consistency'),
                    'relevance': avg_score('relevance'),    
                    'fluency': avg_score('fluency'),        
                    'coherence': avg_score('coherence')
                }
            
            processed['system_id'] = str(post.get('model_id', 'unknown_model'))

        else:
            # Fallback for unexpected datasets
            processed['source'] = str(
                post.get('text',
                post.get('document',
                post.get('article', '')))
            )
            processed['reference'] = str(
                post.get('summary',
                post.get('highlights', ''))
            )

        # Ensure system_id is robustly extracted across all datasets
        sys_id = post.get('system_id', post.get('model_id', post.get('model', post.get('model_name', post.get('system')))))
        if sys_id:
            processed['system_id'] = str(sys_id)
        else:
            processed['system_id'] = 'human_reference'

        return processed
