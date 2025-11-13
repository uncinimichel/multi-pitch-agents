Multi-Pitch AI Chatbot Project

This project contains the complete source code for a multi-agent, RAG-enabled AI chatbot for the multi-pitch.com website.

The architecture is fully serverless, using AWS Lambda, API Gateway (for throttling), and Amazon S3 Vectors (for the RAG index).

Project Structure

.
├── data/
│   ├── climbs.json         # (You provide) Your list of climb routes
│   ├── weather.json        # (You provide) Your daily weather data
│   └── compendium.md       # (You provide) Your climbing knowledge base
├── ingestion/
│   ├── ingest.py           # Lambda function to build the S3 Vectors RAG index
│   └── requirements.txt    # Python deps for the ingestion function
├── src/
│   ├── orchestrator.py     # Main Lambda: The "brain" / agent orchestrator
│   ├── agents.py           # Python functions for each agent's tools
│   └── requirements.txt    # Python deps for the orchestrator
├── ui/
│   ├── app.py              # Gradio UI for testing the chatbot
│   └── requirements.txt    # Python deps for the Gradio UI
├── js_library/
│   └── multipitch-ai.js    # The final JS library for your website
└── README.md               # This file


Phase 1: Deployment & Ingestion

Step 1: Deploy the AWS Infrastructure

You will need to create the following AWS resources:

S3 Bucket (e.g., multipitch-ai-data):

Upload your climbs.json, weather.json, and compendium.md files to this bucket.

Amazon S3 Vectors Index:

Create a new S3 Vectors index. Note its ARN.

Ingestion Lambda Function (using ingestion/ingest.py):

Create a new Lambda function.

Give this Lambda Read access to your S3 data bucket and Write access to your S3 Vectors index.

Set the DATA_BUCKET, CLIMBS_FILE_KEY, WEATHER_FILE_KEY, COMPENDIUM_FILE_KEY, and S3_VECTORS_INDEX_ARN environment variables on the Lambda.

(Optional) Set up an Amazon EventBridge (CloudWatch Events) Rule to trigger this Lambda on a daily schedule (e.g., cron(0 6 * * ? *) for 6 AM UTC daily).

Orchestrator Lambda Function (using src/orchestrator.py and src/agents.py):

Create a new Lambda function (package src/ as a .zip).

Give this Lambda Read access to your S3 Vectors index.

Give this Lambda SES access (e.g., ses:SendEmail) for the email agent.

Set the S3_VECTORS_INDEX_ARN and FROM_EMAIL_ADDRESS environment variables.

API Gateway (HTTP API):

Create a new HTTP API and create a default route ($default) that integrates with your Orchestrator Lambda.

Throttling (Rate Limiting): In the API Gateway console, go to "Stages," select your stage (e.g., $default), and set the Throttling limits (e.g., Rate: 10 requests/second, Burst: 5). This prevents abuse without complex code.

CORS: Configure CORS to allow your S3 website domain (and localhost for testing).

Step 2: Run the Ingestion

Manually invoke your Ingestion Lambda once to populate the S3 Vectors index for the first time.

Phase 2: Testing with Gradio

Navigate to the ui/ directory.

Install dependencies: pip install -r requirements.txt

Update API_GATEWAY_URL in ui/app.py to your deployed API Gateway endpoint URL.

Run the app: python app.py

Open the local URL in your browser to chat with your agents.

Phase 3: Integrating the JS Library

Update API_GATEWAY_URL in js_library/multipitch-ai.js.

Upload this JS file to your website's server/S3 bucket.

Include it in your index.html and use it to power your on-site chat.

5 New Agent Proposals

Here are 5 additional agents, as requested:

Agent 6: Safety & Risk Agent:

Tool: assess_climb_risk(climb_id, date)

Function: This agent synthesizes data. It checks the RAG weather data for precipitation/wind, checks the RAG climb data for flags like tidal, abseil, looseRock, and provides a summary risk assessment (e.g., "High Risk: This is a tidal sea cliff and the weather indicates high winds and rain.").

Agent 7: Gear Recommendation Agent:

Tool: get_gear_rack(climb_name)

Function: Uses the Compendium RAG to get a default gear list for the grade/style (e.g., "Standard Trad Rack"), then searches the climb-specific RAG for any specific gear notes (e.g., "Bring extra small cams").

Agent 8: Local Logistics Agent:

Tool: find_nearby_services(climb_id, service_type)

Function: Uses the geoLocation from the climb data to query an external API (like Google Places) to find the nearest "campsite," "climbing shop," or "hospital."

Agent 9: Trip Planner Agent:

Tool: create_trip_itinerary(location, duration_days, difficulty)

Function: A meta-agent that chains other tools. It would call get_climb_and_weather_info multiple times to find 3-4 suitable climbs, then call find_nearby_services for lodging.

Agent 10: Visualizer Agent:

Tool: get_climb_visual(climb_name)

Function: Searches the RAG data for the tileImage object associated with the climb and returns the url and attributionText, allowing the UI to display a photo of the climb.
