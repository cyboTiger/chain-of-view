# Aliyun OSS Integration for CoV Agent

This README explains how to set up and use the Aliyun OSS integration for the CoV Agent.

## Overview

The CoV Agent has been enhanced to:
1. Upload screenshots to Aliyun OSS
2. Generate an HTML webpage with the screenshots and AI captions
3. Upload the HTML webpage to Aliyun OSS

This allows you to:
- Keep a record of all navigation sessions
- Share the results with others via a public URL
- Visualize the AI's navigation and reasoning process

## Setup

### 1. Install Required Packages

```bash
pip install oss2 jinja2
```

### 2. Configure Aliyun OSS Credentials

You need to set up your Aliyun OSS credentials to enable the integration.

Option 1: Update the `oss_config.py` file:
```python
# agent/oss_config.py
OSS_ACCESS_KEY_ID = "your_access_key_id"
OSS_ACCESS_KEY_SECRET = "your_access_key_secret"
OSS_ENDPOINT = "oss-cn-hangzhou.aliyuncs.com"  # Change to your endpoint
OSS_BUCKET_NAME = "your-bucket-name"
```

Option 2: Set environment variables:
```bash
export OSS_ACCESS_KEY_ID="your_access_key_id"
export OSS_ACCESS_KEY_SECRET="your_access_key_secret"
export OSS_ENDPOINT="oss-cn-hangzhou.aliyuncs.com"
export OSS_BUCKET_NAME="your-bucket-name"
```

### 3. Bucket Setup

Ensure your Aliyun OSS bucket:
- Has been created in your Aliyun account
- Has appropriate permissions set (public read access is needed for sharing HTML pages)
- CORS (Cross-Origin Resource Sharing) is properly configured if you plan to embed resources

## Usage

When you run the agent, it will automatically:
1. Create a unique session ID for each run (including timestamp)
2. Upload each screenshot to Aliyun OSS with timestamp to ensure uniqueness
3. Generate an HTML page with the screenshots and AI responses
4. Upload the HTML page to Aliyun OSS with timestamp
5. Print the public URLs where you can view the results

The function now returns:
```python
answer, screenshot_count, html_url = agent(scene_id, question_id, question)
```

Where:
- `answer` is the final answer from the AI
- `screenshot_count` is the number of screenshots taken
- `html_url` is the URL to the HTML page (or local path if upload failed)

## Fallback Mechanism

If Aliyun OSS uploads fail, the system will:
1. Continue to save HTML and screenshots locally
2. Return the local path to the HTML file instead of a public URL
3. Print error messages indicating upload failures

## Notes

- The HTML files and screenshots are also saved locally in:
  - `agent/outputs/{scene_id}/screenshots/{question_id}/`
  - `agent/outputs/{scene_id}/html/{question_id}/`
- The OSS path structure is:
  - `CoVX_Project/{session_id}/images/step_{step_number}_{timestamp}.jpg`
  - `CoVX_Project/{session_id}/index_{timestamp}.html`
  - `CoVX_Project/{session_id}/index.html` (copy of the latest version)
- The session ID format includes timestamps: `{scene_id}_{question_id}_{YYYYMMDD_HHMMSS}_{uuid}`
- Each file upload includes a timestamp to ensure uniqueness, even with multiple uploads in rapid succession 