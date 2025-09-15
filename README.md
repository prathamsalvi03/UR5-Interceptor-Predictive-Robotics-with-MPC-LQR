# UR5 Moving Target Interception with MPC + LQR  

This project demonstrates **real-time interception of a moving target** using a **UR5 robotic arm**.  
The control stack integrates **Model Predictive Control (MPC)** for predictive motion planning and **Linear Quadratic Regulator (LQR)** for stabilizing joint-level control.  

---

## 🎥 Demo  
[▶️ Watch the video](./Moving_target_trajectory_tracking.mp4)  

---

## ✨ Features
- **MPC** for predictive planning towards a dynamic target  
- **LQR** for stabilizing joint-level control  
- **Simulation** of real-time interception behavior  

---

## ⚙️ System Architecture
- **Target Tracking**: Position of moving target updated each timestep  
- **MPC Controller**: Computes optimal arm trajectory under constraints  
- **LQR Controller**: Ensures stability and smooth execution of control inputs  
- **Simulation**: Runs in [PyBullet / your sim framework]  

---

## 🚀 Getting Started  

### Prerequisites
- Python 3.x  
- CasADi  
- PyBullet (if simulation)  
- NumPy, SciPy  

### Installation
```bash
git clone https://github.com/<your-username>/ur5-mpc-lqr.git
cd ur5-mpc-lqr



📚 References

Model Predictive Control – Camacho & Bordons

Linear Quadratic Regulator (LQR) – Control Systems literature

🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss.

📜 License

MIT License



