# web/assets

Put the avatar GLB here as `avatar.glb`.

It is not committed — GLBs are large and usually carry their own licence terms.
`.gitignore` excludes `web/assets/*.glb`.

The mesh needs Oculus-style morph targets named `viseme_sil`, `viseme_PP`,
`viseme_FF`, `viseme_TH`, `viseme_DD`, `viseme_kk`, `viseme_CH`, `viseme_SS`,
`viseme_nn`, `viseme_RR`, `viseme_aa`, `viseme_E`, `viseme_ih`, `viseme_oh`,
`viseme_ou`. A Ready Player Me export with "Oculus Visemes" enabled has all
fifteen.

If your avatar names them differently, edit `MORPH_TARGET_NAMES` in
`thozhan/visemes.py` instead of renaming things in the mesh.

Without a GLB here, `web/index.html` falls back to a grey sphere with a box for
a jaw. That is not an avatar — it exists so the websocket-to-morph-weight path
can be verified before you have a real head.
