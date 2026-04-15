## Setup Instructions

### 1. Initialize Virtual Environment

Create a localized Python environment:
```bash
python -m venv venv
```

### 2. Activate Virtual Environment
Activate the environment:

**Windows**
```powershell
venv\Scripts\activate
```

**macOS / Linux**
```bash
source venv/bin/activate
```

### 3. Install Dependencies
Install the required libraries listed in the requirements file:
```bash
pip install -r requirements.txt
```

### 4. Execute Application
Start the Flask web server:
```bash
python app.py
```

Once the server is initialized, access the interface at:
`http://localhost:5000` # Change port if needed in app.py

## Usage Instructions

1. Use the **Choose File** button to select an environmental image.
2. Select **Run Inference** to trigger the classification process.
3. Review the hierarchical results and confidence levels displayed on the results page.
