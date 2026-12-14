# bg26: Blade Creation Tool
Ferrer-Vidal, 2026

This is a toolset for basic turbomachinery blade creation prior to meshing and CFD analysis.

## bg26_profiler

Run bg26_profiler to graphically define a turbomachinery airfoil using basic velocity triangle inputs, solidity and some thickness parameters. The thickness definition is based on NACA4 as a baseline with minimal customization allowed.

The profiler has inputs of chord-based Reynolds and inlet swirl, which can be used for a screening panel solution. These inputs are irrelevant if the panel solution is not used. 

### Panel Solve

You can click on "Panel Solve" under the "bg26_profiler" GUI to screen the airfoil via a 2D panel solution. This calls "bg26_panel" Note that the panel solution is strictily for incompressible potential flow and is only useful as a quick screening of airfoil design. 

### Write Profile

Clicking write profile will write will save blade definition data to a CSV file named "Profiles.csv" in the bg26 folder. This can be used to stack the airfoils later and create a 3D blade geometry. The "Profile Name" text input can be used to identify the blade data in the "Profiles.csv" file. 

## bg26_stacker

The bg26_stacker creates the curve files used by Ansys Turbogrid for Meshing. Before running this program, a csv file following the format of BladeStacking.csv should be created.

The appropriate Blade Stacking csv should be selected along with the output folder desired for the generated curve files. 

The plot option can be chosen to generate a plot useful for a quick check that the geometry has been adequately generated. 

The flip option can be chosen to flip the orientation of SS and PS, which may be needed when generating a CFD model. 

### BladeStacking.csv

This csv file contains the info required to define a 3D blade. 

The first part of the csv defines the number of blades, unit system and coordinates in and out of the blade domain, which are used to create the hub and shroud curve files. 

The second part of the csv file is used to defined the airfoils to stack. The first columns define the streamline radii, stagger, chord, and lean and sweep parameters. The remaining columns are the airfoil data that can be copy-pasted from the "Profiles.csv" file data. 


