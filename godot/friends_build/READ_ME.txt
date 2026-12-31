UrbanMorph towns: walk around 3D towns made by our town generator
====================================================================

You don't need to install anything. Download the app folder for your computer (Mac or Windows) and the towns you
want, keep them together in one "UrbanMorph towns" folder, and double-click an app.
To choose towns, look through "UrbanMorph photo book.pdf" first (11 MB): photos of every town, what it needs,
and a screenshot of what you see when you open it in the app.


1. WHAT TO DOWNLOAD
-------------------
Keep this layout (the apps look for the "towns" folder next to them):

  UrbanMorph towns/
    READ ME.txt
    UrbanMorph photo book.pdf        <- photos of every town (optional)
    Mac/        or   Windows/        <- only the one for your computer (Mac: the apps come as .zip files)
    towns/
      index.json                     <- always needed (tiny)
      coast/  petra/  ...            <- the towns you want

Which app opens which town:

  App                        Towns                                                  Download
  UrbanMorph Walker          Coast town                                             120 MB
                             Petra                                                  250 MB
                             KAIST tropical village                                 250 MB
                             Machu Picchu hill town                                 460 MB
  UrbanMorph KAIST jungle    KAIST jungle city (latest)    (strong computer only)   2.9 GB
                             KAIST jungle city, round 2    (strong computer only)   1.6 GB
  UrbanMorph Snow town       Yemen snow town (falling snow)                         600 MB

The apps add about 180 MB on Mac (490 MB once unzipped) or 310 MB on Windows. If you're unsure, start with the Coast town.

If Google Drive gives you the download as one or more zip files, unzip all of them into the same folder first.
On Windows, don't run the app from inside the zip.


2. FIRST OPEN
-------------
The apps are not signed by Apple or Microsoft, so your computer asks once whether you trust them.

MAC:
  First double-click each app's .zip in the Mac folder; the app appears next to it.
  Then, the easiest way (once for the whole folder):
  1. Open the Terminal app (Applications > Utilities > Terminal).
  2. Type this, with a space at the end, but don't press Enter yet:
         xattr -dr com.apple.quarantine
  3. Drag the "UrbanMorph towns" folder onto the Terminal window, then press Enter.
  4. Double-click an app in the Mac folder.
  Without Terminal: double-click the app, click "Done" on the warning, then go to System Settings > Privacy &
  Security, scroll down and click "Open Anyway" (once per app). If the app then says it can't find the towns folder,
  click "Choose the 'UrbanMorph towns' folder..." and pick the folder.

WINDOWS:
  Double-click the app. If you see "Windows protected your PC", click "More info", then "Run anyway".


3. WALKING
----------
The app opens a menu: pick a town and a time of day (dusk, night, sunset, midday; the snow town also has snow
night and snow dusk). The KAIST jungle cities take up to a minute or two to open.

  Mouse                  look around (click the window first)
  W A S D                walk
  Shift                  run (walking) / go down (flying)
  Space                  jump (walking) / go up (flying)
  F                      switch between walking and flying
  Mouse wheel or + / -   change speed
  Esc                    free the mouse
  Q                      quit (open the app again to pick another town)


4. COMPUTER NEEDED
------------------
Memory each town used on our test Mac (it needs at least this much free):

  Coast town 1.3 GB, Petra 2.2 GB, KAIST tropical village 2.2 GB, Yemen snow town 3.3 GB, Machu Picchu 4.0 GB
      -> fine on most laptops with 8 GB of memory or more.
  KAIST jungle city, round 2: 9.8 GB   -> needs 16 GB of memory or more.
  KAIST jungle city (latest): 15 GB    -> needs 24-32 GB of memory or more and a good graphics card.

Opening time on our test Mac: under 10 seconds for the five lighter towns, about 25 seconds for round 2 and
40 seconds for the latest KAIST city. A laptop can take 2-3 times longer.
The apps were tested only on a Mac (Apple M5 Pro). The Windows apps are built the same way but untested: if
something doesn't work on Windows, please say so.

The towns are a research prototype: the streets were made by our generator, and the buildings were added
automatically. Made with OpenStreetMap data (c) OpenStreetMap contributors, and public terrain data.
