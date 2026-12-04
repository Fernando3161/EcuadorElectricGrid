Hi Fernando,

I’m writing you here to create a single thread of mails if we encounter any problems. I ran the scripts and getting everything in order with the repo. I forked the project into my account and I am working from there. I successfully ran notebooks 00-06a with the modifications below.



While running the notebooks I got some validation and download issues and I think it has to do with Linux/Windows differences, so with Claude I pointed out the issues and fixed them, but you might want to take a look, specially on the last one.



Here are the changes to keep in mind.

Checklist: issues and fixes

(all on branch setup/first-run of my fork: https://github.com/Mateo27007/EcuadorElectricGrid)



Environment build stopped at pip check. anyio needed typing_extensions 4.16 or newer, but 4.15 was installed.
Fix (local only, no repo change): python -m pip install "typing_extensions>=4.16.0". You may want to pin it in environment_ec.yaml.


Notebook 04: GADM boundary file missing. Notebooks 04, 05 and 08 call run_preflight(..., offline=True), so they never download inputs. On Linux/Docker the entrypoint hydrates this file beforehand, but when running notebooks directly on Windows nothing does.
Fix (commit <hash>, “Allow notebooks 04, 05 and 08 preflight to download missing external inputs”): changed offline=True to offline=False in those three notebooks. One line each, outputs not included.


Notebook 05: demand and hydro files failed the size check. Windows writes 2-character line endings and the recorded sizes come from Linux. After normalizing line endings, size and sha256 match yours exactly, so the content is identical.
Fix (commit <hash>, “Normalize line endings for generated artifact checks on Windows...”): added normalize_newlines: lf to the validation: block of demand_profiles_2022_mw and hydro_availability_2022 in config/artifacts.yaml.


Notebook 05: renewable_availability_2022 still differed after normalizing line endings.
Fix (same commit as item 3): added normalize_newlines: lf and updated the recorded values.
bytes: 3149381 to 3149401
sha256: c7b8e9f768f4846f7e13e05a3122663ca6336b1eb32aa183246c55820904b14a to 41624a7f748f39fadd9c107cd54c865832943a3deebf479888f6b69af7cb9000


Comment on item 4: this is the only change that replaces a reference value instead of removing a false alarm. For items 1 to 3 the data was shown to be identical to yours. For item 4 I only recorded what my machine produced, which is 20 bytes larger than your Linux output after normalizing line endings. The file has the expected shape (8760 rows, 30 columns), and notebook 03 ran without errors. I haven’t confirmed why it differs. It could be number formatting differing between operating systems, or the recorded checksum being out of date. Could you compare it with your Linux output? If you have a cleaner explanation, I’ll revert to your original values and fix the cause instead.

Notebooks 00 to 06 have now run through on Windows.



That’s the update of the week for now, I’ll be working on some ideas and reading more in detail the files to understand what needs to be improved and updated.



Kind Regards,


Mateo




Fernando Peñaherrera <fernandopenaherrera@gmail.com>
Do., 19. Nov., 15:02
an mateo.arteaga

Hi Mateo,
thanks for the fixes. I would like only to confirm if it is working in shashas lap.

I will also merge your changes into my main after testing.
These "replication" issues are exactly what I tried to avoid, and I am sorry it did not work out flawlessly. Thanks for fixing the issues for me.

I will check what my machine produces regarding point 4.
