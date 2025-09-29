# -*- coding: utf-8 -*-
"""
Created on Wed Jun  4 11:02:49 2025

@author: clgevers
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os

class NanoparticleCounter:
    def __init__(self):
        self.image = None
        self.gray_image = None
        self.binary_image = None
        self.display_image = None
        self.contours = []
        self.selected_particles = []
        self.particle_centers = []
        self.particle_radii = []
        self.particle_count = 0
        
        # Threshold parameters
        self.threshold_value = 200
        self.min_area = 10
        self.max_area = 1000
        
        # File information
        self.current_filename = "No file loaded"
        
        # Setup GUI
        self.setup_gui()
    
    def setup_gui(self):
        self.root = tk.Tk()
        self.root.title("SEM Nanoparticle Counter")
        self.root.geometry("400x650")
        
        # File operations
        tk.Button(self.root, text="Load SEM Image", command=self.load_image, 
                 font=("Arial", 12), pady=5).pack(pady=10)
        
        # Threshold controls
        threshold_frame = tk.Frame(self.root)
        threshold_frame.pack(pady=10)
        
        tk.Label(threshold_frame, text="Threshold Value:", font=("Arial", 10)).pack()
        self.threshold_scale = tk.Scale(threshold_frame, from_=0, to=255, 
                                      orient=tk.HORIZONTAL, length=300,
                                      command=self.update_threshold)
        self.threshold_scale.set(self.threshold_value)
        self.threshold_scale.pack()
        
        # Area controls
        area_frame = tk.Frame(self.root)
        area_frame.pack(pady=10)
        
        tk.Label(area_frame, text="Min Area:", font=("Arial", 10)).pack()
        self.min_area_scale = tk.Scale(area_frame, from_=1, to=100, 
                                     orient=tk.HORIZONTAL, length=300,
                                     command=self.update_min_area)
        self.min_area_scale.set(self.min_area)
        self.min_area_scale.pack()
        
        tk.Label(area_frame, text="Max Area:", font=("Arial", 10)).pack()
        self.max_area_scale = tk.Scale(area_frame, from_=100, to=5000, 
                                     orient=tk.HORIZONTAL, length=300,
                                     command=self.update_max_area)
        self.max_area_scale.set(self.max_area)
        self.max_area_scale.pack()
        
        # Processing buttons
        tk.Button(self.root, text="Detect Particles", command=self.detect_particles,
                 font=("Arial", 12), bg="#4CAF50", fg="white", pady=5).pack(pady=5)
        
        tk.Button(self.root, text="Open Interactive Editor", command=self.open_interactive_editor,
                 font=("Arial", 12), bg="#2196F3", fg="white", pady=5).pack(pady=5)
        
        tk.Button(self.root, text="Save Final Image", command=self.save_final_image,
                 font=("Arial", 12), bg="#FF5722", fg="white", pady=5).pack(pady=5)
        
        # Count display
        self.count_label = tk.Label(self.root, text="Particle Count: 0", 
                                   font=("Arial", 14, "bold"), fg="red")
        self.count_label.pack(pady=10)
        
        # Control buttons for interactive mode
        control_frame = tk.Frame(self.root)
        control_frame.pack(pady=5)
        
        tk.Button(control_frame, text="Update Count", command=self.update_count_display,
                 font=("Arial", 10), bg="#FF9800", fg="white").pack(side=tk.LEFT, padx=5)
        
        tk.Button(control_frame, text="Reset All", command=self.reset_selection,
                 font=("Arial", 10), bg="#9C27B0", fg="white").pack(side=tk.LEFT, padx=5)
        
        # Instructions
        instructions = """
Interactive Editor Instructions:
1. Load image and detect particles
2. Click 'Open Interactive Editor'
3. In the OpenCV window:
   - Left-click: Add new particle OR toggle existing particle
   - Right-click: Remove existing particle
   - Press 'r' to reset all selections
   - Press 'u' to update count
   - Press 'q' or ESC to close editor
4. Click 'Update Count' to refresh
5. Click 'Save Final Image' to export results

Visual indicators:
- Red circles = Selected particles (counted)
- Blue circles = Deselected particles (not counted)
        """
        tk.Label(self.root, text=instructions, font=("Arial", 8), 
                justify=tk.LEFT, wraplength=380).pack(pady=10)
        
        # Exit button
        tk.Button(self.root, text="Exit", command=self.root.quit,
                 font=("Arial", 12), bg="#f44336", fg="white").pack(pady=10)
    
    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="Select SEM Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.tiff *.bmp *.tif")]
        )
        
        if file_path:
            self.image = cv2.imread(file_path)
            if self.image is None:
                messagebox.showerror("Error", "Could not load image")
                return
            
            self.gray_image = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
            self.current_filename = os.path.basename(file_path)
            messagebox.showinfo("Success", f"Image loaded successfully!\nFile: {self.current_filename}\nSize: {self.image.shape}")
    
    def update_threshold(self, value):
        self.threshold_value = int(value)
    
    def update_min_area(self, value):
        self.min_area = int(value)
    
    def update_max_area(self, value):
        self.max_area = int(value)
    
    def detect_particles(self):
        if self.gray_image is None:
            messagebox.showerror("Error", "Please load an image first")
            return
        
        # Apply threshold
        _, self.binary_image = cv2.threshold(self.gray_image, self.threshold_value, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(self.binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area and extract centers/radii
        self.contours = []
        self.selected_particles = []
        self.particle_centers = []
        self.particle_radii = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_area <= area <= self.max_area:
                # Calculate center
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                else:
                    cx, cy = 0, 0
                
                # Calculate radius
                radius = int(np.sqrt(area / np.pi))
                
                self.contours.append(contour)
                self.selected_particles.append(True)  # Initially all detected particles are selected
                self.particle_centers.append((cx, cy))
                self.particle_radii.append(radius)
        
        self.update_count_display()
        
        messagebox.showinfo("Detection Complete", 
                          f"Detected {len(self.contours)} potential particles\n"
                          f"Selected: {self.particle_count}")
    
    def update_count_display(self):
        self.particle_count = sum(self.selected_particles)
        self.count_label.config(text=f"Particle Count: {self.particle_count}")
    
    def open_interactive_editor(self):
        if not self.contours:
            messagebox.showerror("Error", "Please detect particles first")
            return
        
        # Create a copy of the original image for display
        self.display_image = cv2.cvtColor(self.gray_image, cv2.COLOR_GRAY2BGR)
        
        # Create OpenCV window
        cv2.namedWindow('Interactive Particle Editor', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Interactive Particle Editor', 1200, 800)
        
        # Set mouse callback
        cv2.setMouseCallback('Interactive Particle Editor', self.mouse_callback)
        
        messagebox.showinfo("Interactive Editor", 
                          "OpenCV window opened!\n\n"
                          "Controls:\n"
                          "- Left click: Add particle or toggle existing\n"
                          "- Right click: Remove particle\n"
                          "- 'r': Reset all selections\n"
                          "- 'u': Update count\n"
                          "- 'q' or ESC: Close editor")
        
        # Main loop
        while True:
            # Update display
            self.update_display()
            cv2.imshow('Interactive Particle Editor', self.display_image)
            
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q') or key == 27:  # 'q' or ESC
                break
            elif key == ord('r'):  # Reset
                self.reset_selection()
            elif key == ord('u'):  # Update count
                self.update_count_display()
        
        cv2.destroyAllWindows()
        self.update_count_display()
    
    def update_display(self):
        # Start with original image
        self.display_image = cv2.cvtColor(self.gray_image, cv2.COLOR_GRAY2BGR)
        
        # Draw particles
        for i, (center, radius) in enumerate(zip(self.particle_centers, self.particle_radii)):
            if i < len(self.selected_particles):
                if self.selected_particles[i]:
                    color = (0, 0, 255)  # Red for selected
                    thickness = 2
                else:
                    color = (255, 0, 0)  # Blue for deselected
                    thickness = 1
            else:
                color = (0, 0, 255)  # Red for manually added (always selected)
                thickness = 2
            
            cv2.circle(self.display_image, center, radius, color, thickness)
            
            # Add index number
            cv2.putText(self.display_image, str(i), 
                       (center[0] - 10, center[1] - radius - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Add status text
        status_text = f"Count: {sum(self.selected_particles)} | File: {self.current_filename}"
        cv2.putText(self.display_image, status_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        instructions = "Left-click: Add/Toggle | Right-click: Remove | 'r': Reset | 'u': Update | 'q': Quit"
        cv2.putText(self.display_image, instructions, (10, self.display_image.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # Left click: Add new particle or toggle existing
            closest_idx, min_distance = self.find_closest_particle(x, y)
            
            if closest_idx >= 0 and min_distance < (self.particle_radii[closest_idx] + 20):
                # Toggle existing particle
                self.selected_particles[closest_idx] = not self.selected_particles[closest_idx]
                print(f"Toggled particle {closest_idx}: {'Selected' if self.selected_particles[closest_idx] else 'Deselected'}")
            else:
                # Add new particle
                self.add_manual_particle(x, y)
                
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Right click: Remove particle
            self.remove_particle(x, y)
    
    def find_closest_particle(self, x, y):
        """Find the closest particle to the given coordinates"""
        min_distance = float('inf')
        closest_idx = -1
        
        for i, center in enumerate(self.particle_centers):
            distance = np.sqrt((x - center[0])**2 + (y - center[1])**2)
            if distance < min_distance:
                min_distance = distance
                closest_idx = i
        
        return closest_idx, min_distance
    
    def remove_particle(self, x, y):
        """Remove particle at the given coordinates"""
        closest_idx, min_distance = self.find_closest_particle(x, y)
        
        if closest_idx >= 0 and min_distance < (self.particle_radii[closest_idx] + 20):
            # Remove the particle
            del self.particle_centers[closest_idx]
            del self.particle_radii[closest_idx]
            del self.selected_particles[closest_idx]
            if closest_idx < len(self.contours):
                del self.contours[closest_idx]
            print(f"Removed particle {closest_idx}")
    
    def toggle_particle(self, x, y):
        """Toggle particle selection (kept for compatibility)"""
        closest_idx, min_distance = self.find_closest_particle(x, y)
        
        if closest_idx >= 0 and closest_idx < len(self.selected_particles):
            threshold_distance = self.particle_radii[closest_idx] + 20
            if min_distance < threshold_distance:
                self.selected_particles[closest_idx] = not self.selected_particles[closest_idx]
                print(f"Toggled particle {closest_idx}: {'Selected' if self.selected_particles[closest_idx] else 'Deselected'}")
    
    def add_manual_particle(self, x, y):
        # Default radius for manual particles
        radius = 5
        
        # Add to lists
        self.particle_centers.append((x, y))
        self.particle_radii.append(radius)
        self.selected_particles.append(True)
        
        # Create a dummy contour for consistency
        center = np.array([x, y])
        angles = np.linspace(0, 2*np.pi, 20)
        contour_points = []
        for angle in angles:
            px = int(center[0] + radius * np.cos(angle))
            py = int(center[1] + radius * np.sin(angle))
            contour_points.append([px, py])
        
        new_contour = np.array(contour_points, dtype=np.int32).reshape((-1, 1, 2))
        self.contours.append(new_contour)
        
        print(f"Added manual particle at ({x}, {y})")
    
    def save_final_image(self):
        if self.gray_image is None:
            messagebox.showerror("Error", "Please load an image first")
            return
        
        if not self.particle_centers:
            messagebox.showerror("Error", "Please detect particles first")
            return
        
        # Create final display image
        final_image = cv2.cvtColor(self.gray_image, cv2.COLOR_GRAY2BGR)
        
        # Draw only selected particles
        selected_count = 0
        for i, (center, radius) in enumerate(zip(self.particle_centers, self.particle_radii)):
            if i < len(self.selected_particles) and self.selected_particles[i]:
                cv2.circle(final_image, center, radius, (0, 0, 255), 2)  # Red circles
                cv2.putText(final_image, str(selected_count + 1), 
                           (center[0] - 10, center[1] - radius - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                selected_count += 1
        
        # Add filename and count information
        text_bg_height = 80
        final_image_with_text = np.zeros((final_image.shape[0] + text_bg_height, final_image.shape[1], 3), dtype=np.uint8)
        final_image_with_text[text_bg_height:, :] = final_image
        
        # Add white background for text
        final_image_with_text[:text_bg_height, :] = (255, 255, 255)
        
        # Add text information
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(final_image_with_text, f"File: {self.current_filename}", 
                   (10, 25), font, 0.7, (0, 0, 0), 2)
        cv2.putText(final_image_with_text, f"Nanoparticle Count: {selected_count}", 
                   (10, 55), font, 0.7, (0, 0, 255), 2)
        
        # Save the image in the same folder as the Python script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_filename = f"analyzed_{self.current_filename.split('.')[0]}_count_{selected_count}.png"
        output_path = os.path.join(script_dir, output_filename)
        
        try:
            cv2.imwrite(output_path, final_image_with_text)
            messagebox.showinfo("Success", f"Final image saved as:\n{output_filename}\n\nLocation: {script_dir}\nParticle count: {selected_count}")
        except Exception as e:
            messagebox.showerror("Error", f"Could not save image:\n{str(e)}")
    
    def reset_selection(self):
        # Keep only originally detected particles
        original_count = len([s for s in self.selected_particles if s])
        
        # Reset to original detection count
        if len(self.contours) > 0:
            # Find original particles (those detected, not manually added)
            original_particles = min(len(self.contours), len(self.selected_particles))
            
            # Reset arrays to original size
            self.selected_particles = [True] * original_particles
            self.particle_centers = self.particle_centers[:original_particles]
            self.particle_radii = self.particle_radii[:original_particles]
            self.contours = self.contours[:original_particles]
            
            print("Reset to original detection")
    
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    print("Starting SEM Nanoparticle Counter...")
    print("Make sure you have opencv-python installed: pip install opencv-python")
    app = NanoparticleCounter()
    app.run()