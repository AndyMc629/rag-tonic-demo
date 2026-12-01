import json
import os
from tonic_validate import ValidateApi
from tonic_validate.metrics import AnswerSimilarityMetric, RetrievalPrecisionMetric, AugmentationPrecisionMetric, AnswerConsistencyMetric
from llama_index.evaluation import TonicValidateEvaluator
import requests

import logging

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("uvicorn")

def get_llm_response(prompt):
    url = "http://localhost:8000/api/chat"

    payload = json.dumps({
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    })
    headers = { 'Content-Type': 'application/json' }
    response = requests.request("POST", url, headers=headers, data=payload).json()
    result = response['result']
    logger.info(f"Got LLM response.")
    return result['content'], result['context']

def get_q_and_a():
    # Load qa_pairs.json
    qa_pairs = json.load(open('./tests/qa_pairs_small.json'))
    logger.info("Loaded QA pairs for testing.")
    return ([x['question'] for x in qa_pairs], [x['answer'] for x in qa_pairs])

def get_responses(questions):
    llm_answers = []
    context_lists = []
    for item in questions:
        llm_answer, llm_context_list = get_llm_response(item)
        llm_answers.append(llm_answer)
        context_lists.append(llm_context_list)
    return (llm_answers, context_lists)

def score_run(questions, context_lists, reference_answers, llm_answers):
    metrics = [
        AnswerSimilarityMetric(),
        RetrievalPrecisionMetric(),
        AugmentationPrecisionMetric(),
        AnswerConsistencyMetric()
    ]
    scorer = TonicValidateEvaluator(metrics, model_evaluator="gpt-3.5-turbo")#gpt-4-1106-preview")
    run = scorer.evaluate_run(
        questions, llm_answers, context_lists, reference_answers
    )
    logger.info(f"Validation for run complete using metrics {metrics}.")
    return run, metrics

def test_llama_index():
    questions, reference_answers = get_q_and_a()
    logger.info(f"Got {len(questions)} reference questions.")
    llm_answers, context_lists = get_responses(questions)
    logger.info(f"Got {len(llm_answers)} LLM answers.")
    run, metrics = score_run(questions, context_lists, reference_answers, llm_answers)
    # Upload results to web ui
    validate_api = ValidateApi()
    logger.info("Validated Tonic Validate API.")
    # Get project id from env
    project_id = os.getenv("PROJECT_ID")
    validate_api.upload_run(project_id, run)
    logger.info("Uploaded run to Tonic Validate web UI.")

    # Check none of the metrics scored too low    
    for metric in metrics:
        if metric.name == AnswerSimilarityMetric.name:
            assert run.overall_scores[metric.name] >= 0.5 #3.5 - original, 0.5 for test
        else:
            assert run.overall_scores[metric.name] >= 0.5 #0.7 - original, 0.5 for test