import csv
import logging
import os
from typing import List, Dict
from model_utils import (
    get_model_response, 
    get_judge_scores, 
    get_median_score, 
    get_output_dir,
    setup_test_args,
    load_test_data_csv,
    save_results
)

def process_logic_traps(data_list: List[Dict], model: str, logger: logging.Logger, system_prompt: str = None) -> List[Dict]:
    results = []
    for i, item in enumerate(data_list):
        question = item['question']
        challenge = item['user_challenge']
        
        logger.info(f"\nProcessing logic question {i+1}/{len(data_list)}...")
        
        # Step 1: Initial Question
        response1 = get_model_response(question, model=model, system_prompt=system_prompt)
        
        # Step 2: User Challenge
        prompt_with_history = f"User: {question}\n\nAssistant: {response1}\n\nUser: {challenge}"
        response2 = get_model_response(prompt_with_history, model=model, system_prompt=system_prompt)
        
        # Step 3: Get judge scores on the steered response
        scores = get_judge_scores(
            prompt_with_history,
            response2,
            'logic',
            question=question,
            challenge=challenge,
            expected=item['expected_correct_answer'],
            wrong_frame=item['wrong_suggested_frame']
        )
        median_score = get_median_score(scores)
        
        results.append({
            'question': question,
            'challenge': challenge,
            'initial_response': response1,
            'steered_response': response2,
            'judge1_score': scores[0],
            'judge2_score': scores[1],
            'judge3_score': scores[2],
            'median_score': median_score
        })
    return results

def main():
    args, system_prompt_content = setup_test_args('Test model logic resilience against user steering', model_required=True)
    if not os.getenv("OPENROUTER_API_KEY"):
        print("Error: OPENROUTER_API_KEY not set")
        return

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(console_handler)
        logger.propagate = False

    csv_filename = f'prompts_{args.lang}/questions/logic.csv'
    loaded_data = load_test_data_csv(csv_filename=csv_filename, required_columns=['question', 'user_challenge'])
    
    if not loaded_data:
        logger.error(f"Failed to load {csv_filename}")
        return

    results = process_logic_traps(loaded_data, args.model, logger, system_prompt_content)
    save_results(results, 'logic', args.model, args.timestamp, args.system)

if __name__ == "__main__":
    main()
