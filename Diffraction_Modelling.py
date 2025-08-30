#Import Libaries
#==============================================================================
import numpy as np
import scipy.integrate as sci
import matplotlib.pyplot as plt
import time

#Physical Constants
#==============================================================================
e0 = 8.85e-12 #F/m, permitivity of free space
c = 3.0e8 #m/s, speed of light

#Global Parameters
#==============================================================================
def UpdateGlobals():
    global wavelength, k, z, x1, x2, y1, y2, R, xp1, xp2, yp1, yp2, constant
    wavelength = 589e-9 #m
    k = (2 * np.pi) / wavelength #1/m, wavenumber
    
    #Near Field (Fresnel)
    #====================
    z = 0.005  #m, Dist between screen and appeture
    x1 = -0.0002  #m, Min screen x-position
    x2 = -x1  #m, Max screen x-position
    y1, y2 = x1, x2 #m, Max and min screen y-positions
    
    xp1, xp2 = -1e-4, 1e-4 #m, Square/ rectangular min/ max apperture x-positions
    yp1, yp2 = -1e-4, 1e-4 #m, Square/ rectangular min/ max apperture y-positions
    R = (xp2 - xp1) / 2 #m, Circulr appature diameter
    
    
    #Far Field (Fraunhofer)
    #======================
    #z = 0.05 #m
    #x1 = -0.005 #m
    #x2 = -x1 #m
    #y1, y2 = x1, x2 #m
    
    #R = 2e-5 #m
    #xp1, xp2 = -1e-5, 1e-5 #m
    #yp1, yp2 = -1e-5, 1e-5 #m
    
    constant = k / (2 * np.pi * z)

#Integrad and Limit Functions
#==============================================================================
def RealKernel(yp, xp, y, x, k, z): #returns the real integrand
        deltaX = x - xp
        deltaY = y - yp
        kernel = np.cos((k / (2 * z)) * (deltaX**2 + deltaY**2)) 
    
        return kernel

def ImagKernel(yp, xp, y, x, k, z): #returns the imaginary integrand
        deltaX = x - xp
        deltaY = y - yp
        kernel = np.sin((k / (2 * z)) * (deltaX**2 + deltaY**2))
    
        return kernel

#Limit functions for changing yp limits (circular appeture)
def LowerLimYp(xp):
        return -np.sqrt(R**2 - xp**2)

def UpperLimYp(xp): 
        return np.sqrt(R**2 - xp**2)


#1D Diffraction from 2D Aperture
#==============================================================================
def OneDimTwoDimApp():
        print("")
        print("===============================")
        print("1D Diffraction From 2D Aperture")
        print("===============================")
        print("")
        
        start_Time = time.time()
        
        #Set arguments for integration
        UpdateGlobals()
        y = 0 #m, y screen coordinate
        N = 100 #nNumber of points
        
        #Arrays for x positions data
        x_Positions = np.linspace(x1, x2, N)
        
        #Define empty arrays for intensity and error data
        intensities = np.zeros(N)
        intensities_Error = np.zeros(N)
        
        #Loop through each point x and calculate the relative intensity at that point 
        for i in range(len(x_Positions)):
            real_Part, real_Error = sci.dblquad(RealKernel, xp2, xp1, yp2, yp1, args=(y, x_Positions[i], k, z), epsabs=1e-10, epsrel=1e-10)
            imag_Part, imag_Error = sci.dblquad(ImagKernel, xp2, xp1, yp2, yp1, args=(y, x_Positions[i], k, z), epsabs=1e-10, epsrel=1e-10)
            
            #Compute value for electric field and intensity
            E = ((k / (2 * z)) * real_Part) + (1j * (k / (2 * z)) * imag_Part) #Complex Electric field
            intensities[i] = e0 * c * np.abs(E)**2
            
            #Compute error of above values
            E_Error = ((k / (2 * z)) * real_Error) + (1j * (k / (2 * z)) * imag_Error)
            intensities_Error[i] = e0 * c * np.abs(E_Error)**2
        
        #Normalise Intensity
        max_Intensity = intensities.max()  
        if max_Intensity > 0: #Avoid zero division error
            intensities /= max_Intensity
        
        #Plot main data
        plt.plot(x_Positions, intensities, label='Results')        
        plt.xlabel("Screen X Coordinate (m)")
        plt.xticks(np.linspace(x1, x2, 5))
        plt.ylabel("Normalised Intensity")
        plt.title(f"Normalised Intensity Against Screen X Coordinate, z = {z:.4f} m")
    
        plt.show()

        #Plot Error Data
        plt.plot(x_Positions, intensities_Error, label='Error')
        plt.xlabel("Screen X Coordinate (m)")
        plt.xticks(np.linspace(x1, x2, 5))
        plt.ylabel("Error in Intensity")
        plt.title(f"Error in Intensity Against Screen X Coordinate, z = {z:.4f} m")
    
        plt.show()
        
        #Output time to execute (out of interest)
        end_Time = time.time()  
        elapsed_Time = end_Time - start_Time
        print(f"Execution time: {elapsed_Time:.4f} seconds")
        
        #Return to main menu
        Menu()
        

#2D Diffraction From 2D Square Aperture
#==============================================================================
def TwoDimTwoDimRecApp():
        print("")
        print("======================================")
        print("2D Diffraction From 2D Square Aperture")
        print("======================================")
        print("")
        
        start_Time = time.time()
        
        #Define parameters for simulation
        N = 100
        
        UpdateGlobals()
        
        x_Positions = np.linspace(x1, x2, N)
        y_Positions = np.linspace(x1, x2, N)

        intensities = np.zeros((N, N))
        intensities_Error = np.zeros((N, N))
        
        
        #Complete integration in oer the 2D apeture area with independant limits
        for i in range(N):
            for j in range(N):
                #Solve integral (numerical integration)
                real_Part, real_Error = sci.dblquad(RealKernel, xp2, xp1, yp1, yp2, args=(y_Positions[i], x_Positions[j], k, z), epsrel=1e-10)
                imag_Part, imag_Error = sci.dblquad(ImagKernel, xp2, xp1, yp1, yp2, args=(y_Positions[i], x_Positions[j], k, z), epsrel=1e-10)
                
                E = constant * complex(real_Part, imag_Part)
                E_Error = constant * complex(real_Error, imag_Error)

                #Solve for intensity/ error at that coordinate on screen
                intensities[i, j] = e0 * c * np.abs(E)**2
                intensities_Error[i] = e0 * c * np.abs(E_Error)**2
        
        #Normalise Intensity
        max_Intensity = intensities.max()  
        if max_Intensity > 0:  
            intensities /= max_Intensity
        
        #Plot main data in a heat map of intensity
        extents = (x1, x2, y1, y2)
        plt.imshow(intensities, vmin=0.0, vmax=1.0*intensities.max(), extent=extents, origin="lower", cmap="nipy_spectral_r")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title(f"Rectangular Diffraction, z = {z:.4f} m")
        plt.colorbar(label="Normalised Intensity")
        plt.show()
        
        #Plot Error Data
        plt.imshow(intensities_Error, vmin=0.0, vmax=1.0*intensities_Error.max(), extent=extents, origin="lower", cmap="nipy_spectral_r")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title(f"Rectangular Diffraction Error, z = {z:.4f} m")
        plt.colorbar(label="Intensity Error")
        plt.show()
        
        end_Time = time.time()
        elapsed_Time = end_Time - start_Time
        print(f"Execution time: {elapsed_Time:.4f} seconds")
        
        Menu()
        
#2D Diffraction From 2D Circular Aperture
#==============================================================================
def TwoDimTwoDimCirApp():
    print("========================================")
    print("2D Diffraction From 2D Circular Aperture")
    print("========================================")  
    print("")
    
    start_Time = time.time()
    
    N = 100
    
    UpdateGlobals()
    
    x_Positions = np.linspace(x1, x2, N)
    y_Positions = np.linspace(x1, x2, N)
    
    intensities = np.zeros((N, N))
    intensities_Error = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            #Calc real and imaginary components of electric field using y limit functions that are dependant on x coordinate (circular apeture)
            real_Part, real_Error = sci.dblquad(RealKernel,-R, R,LowerLimYp, UpperLimYp,args=(y_Positions[i], x_Positions[j], k, z),epsrel=1e-10)
            imag_Part, imag_Error = sci.dblquad(ImagKernel,-R, R,LowerLimYp, UpperLimYp,args=(y_Positions[i], x_Positions[j], k, z),epsrel=1e-10)

            #Compte electric field and error
            E = constant * complex(real_Part, imag_Part)
            E_Error = constant * complex(real_Error, imag_Error)

            #Calc intensity and error at that coordinate
            intensities[i, j] = e0 * c * np.abs(E)**2
            intensities_Error[i, j] = e0 * c * np.abs(E_Error)**2

    #Normalise the intensity
    max_Intensity = intensities.max()  
    if max_Intensity > 0:  
        intensities /= max_Intensity
    
    #Plot main intensity data
    extents = (x1, x2, y1, y2)
    plt.imshow(intensities, vmin=0.0, vmax=1.0, extent=extents, origin="lower", cmap="nipy_spectral_r")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title(f"Circular Diffraction, z = {z:.4f} m")
    plt.colorbar(label="Normalised Intensity")
    plt.show()
    
    #Plot intensity error data
    plt.imshow(intensities_Error, vmin=0.0, vmax=1.0*intensities_Error.max(), extent=extents, origin="lower", cmap="nipy_spectral_r")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title(f"Circular Diffraction Error, z = {z:.4f} m")
    plt.colorbar(label="Intensity Error")
    plt.show()
    
    end_Time = time.time()
    elapsed_Time = end_Time - start_Time
    print(f"Execution time: {elapsed_Time:.4f} seconds")
    
    Menu()
   
#2D Circular Diffraction Using Monte Carlo
#==============================================================================
def TwoDimDifMonteCarlo():
    print("")
    print("=========================================")
    print("2D Circular Diffraction Using Monte Carlo")
    print("=========================================")
    print("")

    start_Time = time.time()

    N_Screen = 100  #No. observation screen positions (100x100)
    N_Samples = 50000  #No. Random Monte Carlo samples

    UpdateGlobals()

    #Only generates samples within circular aperture by rejecting those outside distance R
    valid_Points = 0
    #Empty array of valid positions
    xp_Random = np.zeros(N_Samples)
    yp_Random = np.zeros(N_Samples)
    
    #Loop through until all sampled points are in valid range
    while valid_Points < N_Samples:
        xp = np.random.uniform(-R, R)
        yp = np.random.uniform(-R, R)
        if xp**2 + yp**2 <= R**2:
            xp_Random[valid_Points] = xp
            yp_Random[valid_Points] = yp
            valid_Points += 1

    #Observation screen x and y positions
    x_Positions = np.linspace(x1, x2, N_Screen)
    y_Positions = np.linspace(y1, y2, N_Screen)
    X, Y = np.meshgrid(x_Positions, y_Positions)
    
    #Create empty electric field array - complex and same length as X (N_Screen)
    E = np.zeros_like(X, dtype=complex) #2D array to model each contribution 
    E_Squared_Sum = np.zeros_like(X, dtype=float) #2D array to store sum of E^2

    #Calculate field contributions directly
    for i in range(N_Samples):
        r_Squared = (X - xp_Random[i])**2 + (Y - yp_Random[i])**2 #Pre-calculated constant
        E_Contribution = np.exp(1j * k * r_Squared / (2 * z))
        
        E += E_Contribution  #Sum electric field contributions
        E_Squared_Sum += np.abs(E_Contribution)**2  #Sum electric field squared contributions for error
      
    apeture_Area = 4 * np.pi * R**2 #Calc total area being integrated over
    
    #Calc electric field contribution at each points and error (standard deviation)
    E = constant * apeture_Area * E / N_Samples  #Mean of electric field from equation
    E_Error = constant * apeture_Area * np.sqrt((E_Squared_Sum - np.abs(E)**2) / N_Samples) #Error from equation
    
    #Calc intensity and error
    intensities = e0 * c * np.abs(E)**2
    intensities_Error =  e0 * c * E_Error
    
    #Normalise the intensity
    max_Intensity = intensities.max()  
    if max_Intensity > 0:  
        intensities /= max_Intensity

    #Plot monte carlo data
    extents = (x1, x2, y1, y2)
    plt.imshow(intensities, vmin=0.0, vmax=1.0, extent=extents, origin="lower", cmap="nipy_spectral_r")
    plt.colorbar(label='Normalised Intensity')
    plt.title(f"Circular Diffraction (Monte Carlo), z = {z:.4f} m")
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.show()
    
    #Plot error
    plt.imshow(intensities_Error, vmin=0.0, vmax=intensities_Error.max(), extent=extents, origin="lower", cmap="nipy_spectral_r")
    plt.colorbar(label='Error in Intensity')
    plt.title(f"Circular Diffraction Error (Monte Carlo), z = {z:.4f} m")
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.show()

    end_Time = time.time()
    elapsed_Time = end_Time - start_Time
    print(f"Execution time: {elapsed_Time:.4f} seconds")

    Menu()

#Main Menu
#==============================================================================
def Menu():
    menu_Loop = True
    while menu_Loop == True:
        print("")
        print("=========")
        print("Main Menu")
        print("=========")
        print("Select Program:")
        print("(1) 1D Diffraction from 2D Aperture")
        print("(2) 2D Diffraction From 2D Rectangular Aperture")
        print("(3) 2D Diffraction From 2D Circular Aperture")
        print("(4) 2D Circular Diffraction Using Monte Carlo")
        print("(5) Exit Program")
        
        menu_Input = input()
        print("")
        
        #1D Diffraction from 2D Aperture
        if(menu_Input == "1"):
            menu_Loop = False
            OneDimTwoDimApp()
            
        #2D Diffraction From 2D Rectangular Aperture
        elif(menu_Input == "2"):
            menu_Loop = False
            TwoDimTwoDimRecApp()
          
        #2D Diffraction From 2D Circular Aperture
        elif(menu_Input == "3"):
            menu_Loop = False
            TwoDimTwoDimCirApp()

        #2D Circular Diffraction Using Monte Carlo
        elif(menu_Input == "4"):
            menu_Loop = False
            TwoDimDifMonteCarlo()
        
        #Exit Program
        elif(menu_Input == "5"):
            menu_Loop = False
            print("Program Exited")
            
        #Wrong input
        else:
            print("ERROR: Invalid menu selection input")
            
#Initalise program
#==============================================================================   
Menu()         