import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
from PIL import Image, ImageTk
import os
import cv2
import sys
from pathlib import Path

# Add the current directory to path to import tracker
sys.path.append(str(Path(__file__).parent))
from tracker import PakTrafficVisionTracker

class VehicleCounterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PakTraffic Vision Tracker")
        self.root.geometry("1000x700")
        
        # Initialize variables
        self.video_path = tk.StringVar()
        self.selected_model = tk.StringVar(value="best.pt")
        self.is_playing = False
        self.cap = None
        self.vehicle_tracker = None
        
        # Count variables
        self.counts = {
            'rickshaw': tk.StringVar(value="0"),
            'bus': tk.StringVar(value="0"),
            'truck': tk.StringVar(value="0"),
            'van': tk.StringVar(value="0"),
            'car': tk.StringVar(value="0")
        }
        
        self.setup_ui()
        
    def setup_ui(self):
        """Setup PakTrafficVision GUI with custom colors (UI ONLY)"""

        # -------------------------
        # Color palette
        # -------------------------
        BG_MAIN = "#0f172a"
        BG_CARD = "#020617"
        ACCENT = "#22c55e"
        TEXT_MAIN = "#e5e7eb"
        TEXT_MUTED = "#94a3b8"
        BORDER = "#1e293b"
        FIELD_BG = "#0b1220"
        FIELD_FG = "#e5e7eb"

        style = ttk.Style()
        style.theme_use("clam")

        # Base
        style.configure("TFrame", background=BG_MAIN)
        style.configure("TLabel", background=BG_MAIN, foreground=TEXT_MAIN)

        # Cards
        style.configure("Card.TLabelframe", background=BG_CARD, bordercolor=BORDER, relief="solid")
        style.configure("Card.TLabelframe.Label",
                        background=BG_CARD, foreground=ACCENT, font=("Segoe UI", 11, "bold"))

        # Titles
        style.configure("Title.TLabel", background=BG_MAIN, foreground=ACCENT, font=("Segoe UI", 18, "bold"))
        style.configure("SubTitle.TLabel", background=BG_MAIN, foreground=TEXT_MUTED, font=("Segoe UI", 10))

        # Stats
        style.configure("StatName.TLabel", background=BG_CARD, foreground=TEXT_MAIN, font=("Segoe UI", 11))
        style.configure("StatValue.TLabel", background=BG_CARD, foreground=ACCENT, font=("Segoe UI", 13, "bold"))

        # Buttons
        style.configure("Primary.TButton", background=ACCENT, foreground="#000000",
                        font=("Segoe UI", 10, "bold"), padding=(12, 6))
        style.map("Primary.TButton",
                background=[("active", "#16a34a"), ("disabled", "#14532d")])

        style.configure("Secondary.TButton", background=BORDER, foreground=TEXT_MAIN, padding=(10, 6))
        style.map("Secondary.TButton",
                background=[("active", "#334155"), ("disabled", "#1e293b")])

        # Entry + Combobox (fix white-on-white)
        style.configure("Dark.TEntry", fieldbackground=FIELD_BG, background=FIELD_BG,
                        foreground=FIELD_FG, insertcolor=FIELD_FG)
        style.configure("Dark.TCombobox", fieldbackground=FIELD_BG, background=FIELD_BG,
                        foreground=FIELD_FG, arrowcolor=FIELD_FG)

        # Status
        style.configure("Status.TLabel", background=BORDER, foreground=TEXT_MAIN, padding=(8, 4))

        # -------------------------
        # MAIN LAYOUT USING GRID (fix disappearing footer)
        # -------------------------
        self.root.configure(bg=BG_MAIN)
        self.root.minsize(1000, 650)

        main = ttk.Frame(self.root)
        main.grid(row=0, column=0, sticky="nsew")

        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        # Only the content row expands
        main.grid_rowconfigure(2, weight=1)
        main.grid_columnconfigure(0, weight=1)

        # -------------------------
        # Header (row 0)
        # -------------------------
        header = ttk.Frame(main, padding=12)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        ttk.Label(header, text="PakTrafficVision", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(header,
                text="Pakistan-Specific Vehicle Detection & Counting System",
                style="SubTitle.TLabel").grid(row=1, column=0, sticky="w", pady=(2, 0))

        # -------------------------
        # Configuration (row 1)
        # -------------------------
        config = ttk.LabelFrame(main, text="Configuration", style="Card.TLabelframe")
        config.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 10))
        config.grid_columnconfigure(1, weight=1)

        ttk.Label(config, text="Video Path:").grid(row=0, column=0, padx=10, pady=6, sticky="w")

        path_entry = ttk.Entry(config, textvariable=self.video_path, style="Dark.TEntry")
        path_entry.grid(row=0, column=1, padx=10, pady=6, sticky="ew")

        ttk.Button(config, text="Browse", style="Secondary.TButton",
                command=self.browse_video).grid(row=0, column=2, padx=5, pady=6)

        ttk.Button(config, text="Load Video", style="Primary.TButton",
                command=self.load_video).grid(row=0, column=3, padx=5, pady=6)

        ttk.Label(config, text="Model:").grid(row=1, column=0, padx=10, pady=6, sticky="w")

        model_combo = ttk.Combobox(config, textvariable=self.selected_model,
                                state="readonly", width=22, style="Dark.TCombobox")
        model_combo["values"] = ("best.pt", "yolov8n.pt", "yolov8s.pt",
                                "yolov8m.pt", "yolov8l.pt", "yolov8x.pt")
        model_combo.grid(row=1, column=1, padx=10, pady=6, sticky="w")

        content = ttk.Frame(main)
        content.grid(row=2, column=0, sticky="nsew", padx=12, pady=(0, 10))
        content.grid_rowconfigure(0, weight=1)
        content.grid_columnconfigure(0, weight=1)
        content.grid_columnconfigure(1, weight=0)

        # Video card
        video_card = ttk.LabelFrame(content, text="Live Video Feed", style="Card.TLabelframe")
        video_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        video_card.grid_rowconfigure(0, weight=1)
        video_card.grid_columnconfigure(0, weight=1)

        self.video_label = tk.Label(video_card, text="Video Preview", bg="black", fg="white")
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)

        # Stats card
        stats = ttk.LabelFrame(content, text="Vehicle Counts", style="Card.TLabelframe", width=220)
        stats.grid(row=0, column=1, sticky="ns")
        stats.grid_propagate(False)

        vehicles = ["rickshaw", "bus", "truck", "van", "car"]
        r = 0
        for v in vehicles:
            rowf = ttk.Frame(stats)
            rowf.grid(row=r, column=0, sticky="ew", padx=10, pady=(10 if r == 0 else 6, 0))
            rowf.grid_columnconfigure(0, weight=1)

            ttk.Label(rowf, text=v.title(), style="StatName.TLabel").grid(row=0, column=0, sticky="w")
            ttk.Label(rowf, textvariable=self.counts[v], style="StatValue.TLabel").grid(row=0, column=1, sticky="e")
            r += 1

        ttk.Separator(stats).grid(row=r, column=0, sticky="ew", padx=10, pady=12)
        r += 1

        total_row = ttk.Frame(stats)
        total_row.grid(row=r, column=0, sticky="ew", padx=10, pady=(0, 10))
        total_row.grid_columnconfigure(0, weight=1)

        ttk.Label(total_row, text="TOTAL", background=BG_CARD, foreground=TEXT_MAIN,
                font=("Segoe UI", 13, "bold")).grid(row=0, column=0, sticky="w")

        self.total_var = tk.StringVar(value="0")
        ttk.Label(total_row, textvariable=self.total_var, background=BG_CARD, foreground=ACCENT,
                font=("Segoe UI", 14, "bold")).grid(row=0, column=1, sticky="e")

        # -------------------------
        # Controls + status (row 3) - ALWAYS visible
        # -------------------------
        controls = ttk.Frame(main, padding=(12, 8, 12, 12))
        controls.grid(row=3, column=0, sticky="ew")
        controls.grid_columnconfigure(3, weight=1)

        self.play_btn = ttk.Button(controls, text="Start", style="Primary.TButton", command=self.toggle_play)
        self.play_btn.grid(row=0, column=0, sticky="w", padx=(0, 8))

        ttk.Button(controls, text="Stop", style="Secondary.TButton", command=self.stop_video)\
            .grid(row=0, column=1, sticky="w", padx=(0, 8))

        ttk.Button(controls, text="Reset Counts", style="Secondary.TButton", command=self.reset_counts)\
            .grid(row=0, column=2, sticky="w")

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(controls, textvariable=self.status_var, style="Status.TLabel")\
            .grid(row=0, column=3, sticky="ew", padx=(12, 0))


    
    def browse_video(self):
        """Open file dialog for user to select video file"""
        file_types = [
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
            ("All files", "*.*")
        ]
        filename = filedialog.askopenfilename(title="Select Video File", filetypes=file_types)
        if filename:
            self.video_path.set(filename)
    
    def load_video(self):
        """Load selected video and initialize vehicle tracker"""
        if not self.video_path.get():
            messagebox.showerror("Error", "Please select a video file first")
            return
        
        if not os.path.exists(self.video_path.get()):
            messagebox.showerror("Error", "Video file does not exist")
            return
        
        try:
            # Stop any currently playing video
            self.stop_video()
            
            # Initialize vehicle tracker with selected model and video
            # This creates the tracker object that will process frames
            self.vehicle_tracker = PakTrafficVisionTracker(
                model_path=self.selected_model.get(),
                video_path=self.video_path.get()
            )
            
            # Open video with OpenCV for frame reading
            # This is separate from tracker's video handling - we use it only for getting frames
            self.cap = cv2.VideoCapture(self.video_path.get())
            
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open video file")
                return
            
            # Reset counts display
            self.reset_counts()
            
            # Show first frame to preview
            self.show_first_frame()
            
            self.status_var.set(f"Video loaded: {os.path.basename(self.video_path.get())}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load video: {str(e)}")
    
    def show_first_frame(self):
        """Display the first frame of the video for preview"""
        if self.cap and not self.is_playing:
            # Save current position
            current_pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
            
            # Read first frame
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            
            # Restore position
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos)
            
            if ret:
                # Process and display the frame
                processed_frame = self.process_frame(frame)
                self.display_frame(processed_frame)
    
    def process_frame(self, frame):
        """
        Send frame to tracker.py for processing and get back processed frame with counts
        This is where the main detection/tracking happens
        """
        try:
            if self.vehicle_tracker:
                # Send frame to tracker.py - this runs YOLO detection and ByteTrack tracking
                processed_frame = self.vehicle_tracker.process_frame(frame)
                
                # Update counts from tracker's internal counting
                self.update_counts_from_tracker()
                
                return processed_frame
            return frame
        except Exception as e:
            print(f"Error processing frame: {e}")
            return frame
    
    def update_counts_from_tracker(self):
        """Get current vehicle counts from tracker and update GUI display"""
        if self.vehicle_tracker:
            total = 0
            for vehicle in self.counts.keys():
                count = self.vehicle_tracker.vehicle_counts.get(vehicle, 0)
                self.counts[vehicle].set(str(count))
                total += count
            
            self.total_var.set(str(total))
    
    def display_frame(self, frame):
        """Convert OpenCV frame to format suitable for Tkinter display"""
        try:
            # Convert from BGR (OpenCV) to RGB (Tkinter)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Resize frame to fill available space
            display_frame = self.resize_frame(frame_rgb)
            
            # Convert to ImageTk format for Tkinter
            img = Image.fromarray(display_frame)
            imgtk = ImageTk.PhotoImage(image=img)
            
            # Update the video label with new frame
            self.video_label.configure(image=imgtk)
            self.video_label.image = imgtk
            
        except Exception as e:
            print(f"Error displaying frame: {e}")
    
    def resize_frame(self, frame):
        """Resize frame to fill the available display area"""
        try:
            return cv2.resize(frame, (1230, 550))
            
        except Exception as e:
            print(f"Error resizing frame: {e}")
            return frame
    
    def toggle_play(self):
        """Start or pause video processing and tracking"""
        if not self.cap or not self.vehicle_tracker:
            messagebox.showwarning("Warning", "Please load a video first")
            return
        
        if self.is_playing:
            # Pause video
            self.is_playing = False
            self.play_btn.config(text="Start")
            self.status_var.set("Video paused")
        else:
            # Start video processing in separate thread
            self.is_playing = True
            self.play_btn.config(text="Pause")
            self.status_var.set("Processing video - Tracking vehicles...")
            self.play_video()
    
    def play_video(self):
        """Main video processing loop - runs in separate thread to avoid freezing GUI"""
        def video_loop():
            while self.is_playing and self.cap and self.vehicle_tracker:
                # Read frame from video
                ret, frame = self.cap.read()
                if not ret:
                    # End of video reached
                    self.root.after(0, self.video_ended)
                    break
                
                # Process frame through tracker (detection + tracking + counting)
                processed_frame = self.process_frame(frame)
                
                # Display processed frame in main thread
                self.root.after(0, self.display_frame, processed_frame)
                
                # Control playback speed to match video FPS
                fps = self.cap.get(cv2.CAP_PROP_FPS)
                delay = max(1, int(1000 / fps)) if fps > 0 else 30
                
                # Small delay to maintain natural video speed
                import time
                time.sleep(delay / 1000.0)
        
        # Start video processing in background thread
        thread = threading.Thread(target=video_loop, daemon=True)
        thread.start()
    
    def video_ended(self):
        """Handle video completion"""
        self.stop_video()
        self.status_var.set("Video completed - Tracking finished")
        messagebox.showinfo("Complete", "Video processing completed!\nCheck the counts panel for final results.")
    
    def stop_video(self):
        self.is_playing = False
        self.play_btn.config(text="Start")
        
        if self.cap:
            # Reset video to beginning
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            # Show first frame again
            self.show_first_frame()
        
        # RESET THE COUNTS TOO!
        self.reset_counts()
        
        self.status_var.set("Video stopped")
    
    def reset_counts(self):
        """Reset all vehicle counts to zero"""
        if self.vehicle_tracker:
            # Reset tracker's internal counts
            self.vehicle_tracker.vehicle_counts = {vehicle: 0 for vehicle in self.vehicle_tracker.vehicle_classes}
            self.vehicle_tracker.counted_ids = set()
        
        # Reset GUI display counts
        for count_var in self.counts.values():
            count_var.set("0")
        self.total_var.set("0")
        
        self.status_var.set("Counts reset")
    
    def on_closing(self):
        """Cleanup when application is closed"""
        self.is_playing = False
        if self.cap:
            self.cap.release()
        self.root.destroy()

def main():
    root = tk.Tk()
    app = VehicleCounterApp(root)
    
    # Handle window close event
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Start the application
    root.mainloop()

if __name__ == "__main__":
    main()