import io
import torch
import torch.nn as nn
from torchvision import transforms, models
from flask import Flask, request, jsonify, render_template_string
from PIL import Image

app = Flask(__name__)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


infer_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

def build_efficientnet(num_classes, dropout=0.3):
    model = models.efficientnet_v2_s(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )
    return model

def load_model(path, dropout=0.3):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    classes = checkpoint["classes"]
    num_classes = len(classes)
    model = build_efficientnet(num_classes, dropout)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, classes

# Load models
print(f"Loading models on {device}...")
stage1_model,      stage1_classes      = load_model("REMODELED-stage1_environment_model.pth",  dropout=0.3)
marine_model,      marine_classes      = load_model("marine_specialist_best.pth",               dropout=0.35)
terrestrial_model, terrestrial_classes = load_model("terrestrial_specialist_best.pth",          dropout=0.35)
print("All models loaded.")
print(f"  Stage 1 classes   : {stage1_classes}")
print(f"  Marine classes    : {marine_classes}")
print(f"  Terrestrial classes: {terrestrial_classes}")

#Inference helper 
def predict(model, tensor):
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0).to(device))
        probs  = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
    return probs

#HTML (barebones)
HTML = """
<!DOCTYPE html>
<html>
<head><title>EcoHub Model Tester</title></head>
<body>
<h1>EcoHub Hierarchical Model Tester</h1>
<p>Upload an image to run it through the three classification models.</p>

<form id="uploadForm" enctype="multipart/form-data">
  <input type="file" id="imageInput" name="image" accept="image/*" required>
  <button type="submit">Run Inference</button>
</form>

<div id="preview"></div>
<div id="results"></div>

<script>
document.getElementById("uploadForm").addEventListener("submit", async function(e) {
  e.preventDefault();
  const file = document.getElementById("imageInput").files[0];
  if (!file) return;

  // Show preview
  const reader = new FileReader();
  reader.onload = ev => {
    document.getElementById("preview").innerHTML =
      '<br><img src="' + ev.target.result + '" style="max-width:400px;max-height:400px"><br>';
  };
  reader.readAsDataURL(file);

  document.getElementById("results").innerHTML = "<p><em>Running inference...</em></p>";
  const fd = new FormData();
  fd.append("image", file);

  try {
    const resp = await fetch("/predict", { method: "POST", body: fd });
    const data = await resp.json();

    if (data.error) {
      document.getElementById("results").innerHTML = "<p><b>Error:</b> " + data.error + "</p>";
      return;
    }

    let html = "<hr><h2>Results</h2>";

    // Stage 1
    html += "<h3>Stage 1 &mdash; Environment Router</h3>";
    html += "<table border='1' cellpadding='4'>";
    html += "<tr><th>Class</th><th>Confidence</th></tr>";
    for (const [cls, conf] of data.stage1) {
      const isBest = cls === data.stage1_pred;
      html += "<tr" + (isBest ? " style='font-weight:bold'" : "") + ">";
      html += "<td>" + cls + (isBest ? " &#10004;" : "") + "</td>";
      html += "<td>" + (conf * 100).toFixed(2) + "%</td></tr>";
    }
    html += "</table>";
    html += "<p>Prediction: <b>" + data.stage1_pred + "</b></p>";

    if (data.stage1_pred === "clean") {
      html += "<p><em>Image classified as clean &mdash; no specialist model needed.</em></p>";
    } else {
      const stage = data.stage1_pred;
      html += "<h3>Stage 2 &mdash; " + stage.charAt(0).toUpperCase() + stage.slice(1) + " Specialist</h3>";
      html += "<table border='1' cellpadding='4'>";
      html += "<tr><th>Class</th><th>Confidence</th></tr>";
      for (const [cls, conf] of data.stage2) {
        const isBest = cls === data.stage2_pred;
        html += "<tr" + (isBest ? " style='font-weight:bold'" : "") + ">";
        html += "<td>" + cls + (isBest ? " &#10004;" : "") + "</td>";
        html += "<td>" + (conf * 100).toFixed(2) + "%</td></tr>";
      }
      html += "</table>";
      html += "<p>Final Prediction: <b>" + data.stage2_pred + "</b></p>";
    }

    document.getElementById("results").innerHTML = html;
  } catch (err) {
    document.getElementById("results").innerHTML = "<p><b>Network error:</b> " + err + "</p>";
  }
});
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/predict", methods=["POST"])
def predict_route():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Cannot open image: {e}"}), 400

    tensor = infer_transform(img)

    # Stage 1
    s1_probs    = predict(stage1_model, tensor)
    s1_pred_idx = int(torch.tensor(s1_probs).argmax())
    s1_pred     = stage1_classes[s1_pred_idx]
    s1_pairs    = list(zip(stage1_classes, s1_probs))

    result = {
        "stage1":      s1_pairs,
        "stage1_pred": s1_pred,
    }

    # Stage 2 — only for marine or terrestrial
    if s1_pred == "marine":
        s2_probs   = predict(marine_model, tensor)
        s2_classes = marine_classes
    elif s1_pred == "terrestrial":
        s2_probs   = predict(terrestrial_model, tensor)
        s2_classes = terrestrial_classes
    else:
        return jsonify(result)   # clean — done

    s2_pred_idx       = int(torch.tensor(s2_probs).argmax())
    result["stage2"]      = list(zip(s2_classes, s2_probs))
    result["stage2_pred"] = s2_classes[s2_pred_idx]

    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
