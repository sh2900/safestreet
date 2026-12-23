const express = require("express");
const jwt = require("jsonwebtoken");
require("dotenv").config();

const router = express.Router();

/* The admin login is set in backend/.env, never in the code (see .env.example) */
const { ADMIN_EMAIL, ADMIN_PASSWORD, JWT_SECRET } = process.env;

/* ===================== ADMIN LOGIN ===================== */
router.post("/admin-login", (req, res) => {
  // Refuse every login until all three are set, so there is no default to guess
  if (!ADMIN_EMAIL || !ADMIN_PASSWORD || !JWT_SECRET) {
    console.error("Admin login is off: set ADMIN_EMAIL, ADMIN_PASSWORD and JWT_SECRET in backend/.env");
    return res.status(503).json({ message: "Admin login is not set up" });
  }

  const { email, password } = req.body;

  if (email === ADMIN_EMAIL && password === ADMIN_PASSWORD) {
    const token = jwt.sign({ email, role: "admin" }, JWT_SECRET, {
      expiresIn: "7d",
    });

    return res.status(200).json({
      user: {
        fullName: "Admin",
        email: ADMIN_EMAIL,
        role: "admin",
      },
      token,
    });
  }

  return res.status(401).json({
    message: "Invalid admin credentials",
  });
});

/* ===================== ADMIN CHECK ===================== */
router.get("/check", (req, res) => {
  res.json({
    success: true,
    message: "Admin route working",
  });
});

module.exports = router;
