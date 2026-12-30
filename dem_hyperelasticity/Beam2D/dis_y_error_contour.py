# trace generated using paraview version 5.11.0
#import paraview
#paraview.compatibility.major = 5
#paraview.compatibility.minor = 11

#### import the simple module from the paraview
from pathlib import Path
from paraview.simple import *

# Set this to "mont", "trap" or "simp" before running in ParaView.
rule = "simp"
output = Path(__file__).resolve().parent / "output"
field_path = output / "dem" / f"NeoHook_KAN_{rule}_disy_error.vtu"
#### disable automatic camera reset on 'Show'
paraview.simple._DisableFirstRenderCameraReset()

# create a new 'XML Unstructured Grid Reader'
beam_error = XMLUnstructuredGridReader(registrationName=field_path.name, FileName=[str(field_path)])
beam_error.PointArrayStatus = ['dis_Y_error']

# Properties modified on beam_error
beam_error.TimeArray = 'None'

# get active view
renderView1 = GetActiveViewOrCreate('RenderView')

# show data in view
beam_errorDisplay = Show(beam_error, renderView1, 'UnstructuredGridRepresentation')

# get color transfer function/color map for 'dis_Y_error'
dis_Y_errorLUT = GetColorTransferFunction('dis_Y_error')

# get opacity transfer function/opacity map for 'dis_Y_error'
dis_Y_errorPWF = GetOpacityTransferFunction('dis_Y_error')

# trace defaults for the display properties.
beam_errorDisplay.Representation = 'Surface'
beam_errorDisplay.ColorArrayName = ['POINTS', 'dis_Y_error']
beam_errorDisplay.LookupTable = dis_Y_errorLUT
beam_errorDisplay.SelectTCoordArray = 'None'
beam_errorDisplay.SelectNormalArray = 'None'
beam_errorDisplay.SelectTangentArray = 'None'
beam_errorDisplay.OSPRayScaleArray = 'dis_Y_error'
beam_errorDisplay.OSPRayScaleFunction = 'PiecewiseFunction'
beam_errorDisplay.SelectOrientationVectors = 'None'
beam_errorDisplay.ScaleFactor = 0.4
beam_errorDisplay.SelectScaleArray = 'dis_Y_error'
beam_errorDisplay.GlyphType = 'Arrow'
beam_errorDisplay.GlyphTableIndexArray = 'dis_Y_error'
beam_errorDisplay.GaussianRadius = 0.02
beam_errorDisplay.SetScaleArray = ['POINTS', 'dis_Y_error']
beam_errorDisplay.ScaleTransferFunction = 'PiecewiseFunction'
beam_errorDisplay.OpacityArray = ['POINTS', 'dis_Y_error']
beam_errorDisplay.OpacityTransferFunction = 'PiecewiseFunction'
beam_errorDisplay.DataAxesGrid = 'GridAxesRepresentation'
beam_errorDisplay.PolarAxes = 'PolarAxesRepresentation'
beam_errorDisplay.ScalarOpacityFunction = dis_Y_errorPWF
beam_errorDisplay.ScalarOpacityUnitDistance = 0.15126634134114414
beam_errorDisplay.OpacityArrayName = ['POINTS', 'dis_Y_error']
beam_errorDisplay.SelectInputVectors = [None, '']
beam_errorDisplay.WriteLog = ''

# init the 'PiecewiseFunction' selected for 'ScaleTransferFunction'
beam_errorDisplay.ScaleTransferFunction.Points = [0.0, 0.0, 0.5, 0.0, 0.0540975923090925, 1.0, 0.5, 0.0]

# init the 'PiecewiseFunction' selected for 'OpacityTransferFunction'
beam_errorDisplay.OpacityTransferFunction.Points = [0.0, 0.0, 0.5, 0.0, 0.0540975923090925, 1.0, 0.5, 0.0]

# reset view to fit data
renderView1.ResetCamera(False)

#changing interaction mode based on data extents
renderView1.InteractionMode = '2D'
renderView1.CameraPosition = [2.0, 0.5, 10000.0]
renderView1.CameraFocalPoint = [2.0, 0.5, 0.0]

# get the material library
materialLibrary1 = GetMaterialLibrary()

# show color bar/color legend
beam_errorDisplay.SetScalarBarVisibility(renderView1, True)

# update the view to ensure updated data information
renderView1.Update()

# get 2D transfer function for 'dis_Y_error'
dis_Y_errorTF2D = GetTransferFunction2D('dis_Y_error')

# get color legend/bar for dis_Y_errorLUT in view renderView1
dis_Y_errorLUTColorBar = GetScalarBar(dis_Y_errorLUT, renderView1)

# change scalar bar placement
dis_Y_errorLUTColorBar.WindowLocation = 'Any Location'
dis_Y_errorLUTColorBar.Position = [0.07928118393234684, 0.25250278086763067]
dis_Y_errorLUTColorBar.ScalarBarLength = 0.32999999999999974

# change scalar bar placement
dis_Y_errorLUTColorBar.Position = [0.07928118393234684, 0.41601779755283647]
dis_Y_errorLUTColorBar.ScalarBarLength = 0.16648498331479394

# change scalar bar placement
dis_Y_errorLUTColorBar.Position = [0.05073995771670202, 0.41601779755283647]

# Apply a preset using its name. Note this may not work as expected when presets have duplicate names.
dis_Y_errorLUT.ApplyPreset('Turbo', True)

# Properties modified on dis_Y_errorLUTColorBar
dis_Y_errorLUTColorBar.LabelColor = [0.0, 0.0, 0.16000610360875867]

# Properties modified on renderView1
renderView1.UseColorPaletteForBackground = 0

# Properties modified on renderView1
renderView1.Background = [1.0, 1.0, 1.0]

# get layout
layout1 = GetLayout()

# layout/tab size in pixels
layout1.SetSize(946, 899)

# current camera placement for renderView1
renderView1.InteractionMode = '2D'
renderView1.CameraPosition = [2.0, 0.5, 10000.0]
renderView1.CameraFocalPoint = [2.0, 0.5, 0.0]
renderView1.CameraParallelScale = 3.018319473233409

# save screenshot
SaveScreenshot(str(output / f"Beam_KAN_{rule}_disy_error.png"), renderView1, ImageResolution=[946, 899])

#================================================================
# addendum: following script captures some of the application
# state to faithfully reproduce the visualization during playback
#================================================================

#--------------------------------
# saving layout sizes for layouts

# layout/tab size in pixels
layout1.SetSize(946, 899)

#-----------------------------------
# saving camera placements for views

# current camera placement for renderView1
renderView1.InteractionMode = '2D'
renderView1.CameraPosition = [2.0, 0.5, 10000.0]
renderView1.CameraFocalPoint = [2.0, 0.5, 0.0]
renderView1.CameraParallelScale = 3.018319473233409

#--------------------------------------------
# uncomment the following to render all views
# RenderAllViews()
# alternatively, if you want to write images, you can use SaveScreenshot(...).