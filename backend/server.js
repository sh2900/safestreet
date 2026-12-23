const express = require("express");
const multer = require("multer");
const axios = require("axios");
const FormData = require("form-data");
const fs = require("fs");
const path = require("path");
const cors = require("cors");
const mongoose = require("mongoose");
const dotenv = require("dotenv");
const { v4: uuidv4 } = require("uuid");


const sendSeverityAlert = require("./mailer").sendSeverityAlert;
const sendResolvedEmail = require("./mailer").sendResolvedEmail;

const Analysis = require("./models/Analysis");
const Report = require("./models/Report");
const Repair = require("./models/Repair");

const authRoutes = require("./routes/auth");
const adminAuthRoutes = require("./routes/adminAuth");

dotenv.config();

const app = express();

/* ===================== MIDDLEWARE ===================== */
app.use(cors({ origin: "*" }));
app.use(express.json());
app.use("/uploads", express.static("public/uploads"));
app.use(express.urlencoded({ extended: true }));

app.use("/api/auth", authRoutes);
app.use("/auth", adminAuthRoutes);
app.use("/api/reports", require("./routes/reports"));

console.log("✅ Auth routes mounted");

/* ===================== DATABASE ===================== */
mongoose
  .connect(process.env.MONGO_URI)
  .then(() => console.log("✅ MongoDB connected"))
  .catch(err => console.error("❌ MongoDB error:", err));

/* ===================== CONSTANTS ===================== */
const CLASS_LABELS = [
  "Longitudinal Crack",
  "Transverse Crack",
  "Alligator Crack",
  "Pothole"
];

const SEVERITY_LABELS = ["Low", "Medium", "High"];

/* ===================== MULTER ===================== */
const memoryUpload = multer({ storage: multer.memoryStorage() });

/* ===================== HELPERS ===================== */
const MODEL_URL = "http://localhost:5001";

const askModel = (endpoint, file, options = {}) => {
  const form = new FormData();
  form.append("image", file.buffer, {
    filename: file.originalname || "upload.jpg",
    contentType: file.mimetype || "image/jpeg",
  });
  return axios.post(`${MODEL_URL}${endpoint}`, form, {
    headers: form.getHeaders(),
    timeout: 50000,
    ...options,
  });
};

// The app sends location as a JSON string: {"latitude": .., "longitude": ..}
const formatLocation = (raw) => {
  try {
    const { latitude, longitude } = JSON.parse(raw);
    if (Number.isFinite(latitude) && Number.isFinite(longitude)) {
      return `${latitude.toFixed(6)}, ${longitude.toFixed(6)}`;
    }
  } catch {
    // no location, or not valid JSON
  }
  return undefined;
};

/* ===================== TEST ROUTE ===================== */
app.get("/", (req, res) => {
  res.send("🚀 SafeStreet Backend Running");
});

/* ===================== UPLOAD & ANALYZE ===================== */
app.post(
  "/upload-and-analyze",
  memoryUpload.single("image"),
  async (req, res) => {
    if (!req.file) {
      return res.status(400).json({ error: "No file uploaded" });
    }

    try {
      const { data } = await askModel("/analyze/json", req.file);

      // A clean road is a normal result: nothing to save or email
      if (data.damage_detected === false) {
        return res.json({
          damage_detected: false,
          summary: data.summary,
          image_url: null,
        });
      }

      const { type, severity, bbox_pixels, summary } = data;
      const predictedClass = CLASS_LABELS.indexOf(type);
      const severityIndex = SEVERITY_LABELS.indexOf(severity);

      if (predictedClass === -1 || severityIndex === -1) {
        return res.status(400).json({ error: "Invalid model output" });
      }

      const annotated = await askModel("/analyze/annotate", req.file, {
        responseType: "arraybuffer",
      });
      const annotatedImageBuffer = Buffer.from(annotated.data);
      const filename = `annotated_${Date.now()}.png`;
      await fs.promises.writeFile(
        path.join(__dirname, "public/uploads", filename),
        annotatedImageBuffer
      );

      const email = req.body.email || "user@example.com";

      const report = await Report.create({
        reportId: `rep_${uuidv4()}`,
        location: formatLocation(req.body.location),
        email,
        damageType: type,
        severity,
        priority:
          severity === "High"
            ? "High"
            : severity === "Medium"
            ? "Medium"
            : "Low",
        description: summary || `Detected ${type} with ${severity} severity.`,
        imageData: annotatedImageBuffer,
        contentType: "image/png",
        createdAt: new Date(),
      });

      await Repair.create({
        reportId: report._id,
        email,
        status: "pending",
      });

      try {
        await sendSeverityAlert({
          damageType: type,
          severityLabel: severity,
          file: {
            buffer: annotatedImageBuffer,
            filename,
            contentType: "image/png",
          },
        });
      } catch (mailErr) {
        console.error("❌ Email error:", mailErr.message);
      }

      res.json({
        damage_detected: true,
        predicted_class: predictedClass,
        damage_type: type,
        severity: severityIndex,
        severity_label: severity,
        bbox: bbox_pixels,
        summary: summary || `Detected ${type} with ${severity} severity.`,
        image_url: `/reports/${report._id}/image`,
      });
    } catch (err) {
      console.error("❌ Analysis error:", err.message);
      res.status(500).json({ error: "Analysis failed" });
    }
  }
);

/* ===================== SERVE IMAGE ===================== */
app.get("/reports/:id/image", async (req, res) => {
  try {
    const report = await Report.findById(req.params.id);
    if (!report || !report.imageData) {
      return res.status(404).send("Image not found");
    }
    res.set("Content-Type", report.contentType);
    res.send(report.imageData);
  } catch {
    res.status(500).send("Server error");
  }
});

/* ===================== REPORT LIST ===================== */
app.get("/api/images/reports", async (req, res) => {
  try {
    const reports = await Report.find().lean();
    res.json(
      reports.map(r => ({
        id: r._id,
        email: r.email,
        location: r.location,
        damageType: r.damageType,
        severity: r.severity,
        priority: r.priority,
        status: r.status || "Pending",
        createdAt: r.createdAt,
        image: `/reports/${r._id}/image`,
        description: r.description,
      }))
    );
  } catch (err) {
    res.status(500).json({ error: "Failed to fetch reports" });
  }
});

/* ===================== REPAIRS ===================== */
app.get("/api/repairs", async (req, res) => {
  const repairs = await Repair.find().sort({ createdAt: -1 });
  res.json(repairs);
});

app.patch("/api/repairs/:id/complete", async (req, res) => {
  const repair = await Repair.findByIdAndUpdate(
    req.params.id,
    { status: "completed", completedAt: new Date() },
    { new: true }
  );

  if (!repair) return res.status(404).json({ message: "Repair not found" });

  // Keep the report in step, so Analytics shows it as resolved
  await Report.findByIdAndUpdate(repair.reportId, { status: "Resolved" });

  await sendResolvedEmail(repair.email, repair.reportId);
  res.json(repair);
});

/* ===================== ANALYZE ONLY ===================== */
// For the dashboard's AI Analysis page: shows the result, saves and emails nothing
app.post("/analyze-only", memoryUpload.single("image"), async (req, res) => {
  if (!req.file) {
    return res
      .status(400)
      .json({ success: false, message: "No image uploaded" });
  }

  try {
    const { data } = await askModel("/analyze/json", req.file);
    const annotated = await askModel("/analyze/annotate", req.file, {
      responseType: "arraybuffer",
    });
    const type = annotated.headers["content-type"] || "image/png";

    res.json({
      success: true,
      prediction:
        data.damage_detected === false
          ? { type: "No damage found", severity: "None" }
          : { type: data.type, severity: data.severity },
      annotatedImage: `data:${type};base64,${Buffer.from(annotated.data).toString("base64")}`,
    });
  } catch (err) {
    console.error("❌ Analyze-only error:", err.message);
    res.status(500).json({
      success: false,
      message: "Analysis failed. Check that the model server is running.",
    });
  }
});

/* ===================== 404 HANDLER ===================== */
app.use((req, res) => {
  res.status(404).send("❌ Route not found");
});

/* ===================== START SERVER ===================== */
const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`🚀 Server running on port ${PORT}`);
});
