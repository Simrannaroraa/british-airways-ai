"""
Lambda Function: British Airways Customer Satisfaction Prediction
Course Project - Build AI with AWS | Week 4

Features:
1. Accepts customer review through API Gateway.
2. Performs customer satisfaction prediction.
3. Returns sentiment, confidence and recommendation.
4. Can be extended to use S3, DynamoDB and Amazon Bedrock.
"""

import json

def predict_review(review):
    review = review.lower()

    if "excellent" in review or "good" in review:
        return {
            "prediction": "Satisfied",
            "confidence": 0.95,
            "recommendation": "Positive experience. Highlight as customer testimonial."
        }

    elif "delay" in review or "bad" in review:
        return {
            "prediction": "Dissatisfied",
            "confidence": 0.92,
            "recommendation": "Prioritize customer follow-up and investigate service issues."
        }

    else:
        return {
            "prediction": "Neutral",
            "confidence": 0.75,
            "recommendation": "Monitor recurring feedback for improvement."
        }


def lambda_handler(event, context):

    if "body" in event:
        body = json.loads(event["body"]) if isinstance(event["body"], str) else event["body"]
    else:
        body = event

    review = body.get("review", "")

    result = predict_review(review)

    return {
        "statusCode": 200,
        "headers": {
            "Content-Type": "application/json"
        },
        "body": json.dumps({
            "review": review,
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "recommendation": result["recommendation"]
        })
    }