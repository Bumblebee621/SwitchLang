{
  description = "SwitchLang English/Hebrew keyboard layout auto-switcher";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
        in
        rec {
          switchlang = pkgs.callPackage ./nix/package.nix { };
          default = switchlang;
        }
      );

      apps = forAllSystems (system: {
        default = {
          type = "app";
          program = "${self.packages.${system}.switchlang}/bin/switchlang";
          meta.description = "English/Hebrew keyboard layout auto-switcher";
        };
      });

      checks = forAllSystems (system: {
        inherit (self.packages.${system}) switchlang;
        module-eval =
          let
            pkgs = import nixpkgs { inherit system; };
            evalSystem =
              extra:
              nixpkgs.lib.nixosSystem {
                inherit system;
                modules = [
                  self.nixosModules.default
                  {
                    boot.loader.grub.device = "nodev";
                    fileSystems."/" = {
                      device = "nodev";
                      fsType = "ext4";
                    };
                    system.stateVersion = "25.11";
                    services.switchlang = {
                      enable = true;
                      user = "alice";
                    };
                  }
                  extra
                ];
              };
            getSwitchlangRules =
              sys:
              let
                matches = builtins.filter (
                  p: (p.name or "") == "72-switchlang-private.rules"
                ) sys.config.services.udev.packages;
              in
              assert nixpkgs.lib.assertMsg (
                builtins.length matches == 1
              ) "expected exactly one 72-switchlang-private.rules udev package";
              (builtins.head matches).text;
            defaultSys = evalSystem { };
            keydSys = evalSystem {
              hardware.uinput.enable = true;
              services.keyd.enable = true;
            };
            seat1Sys = evalSystem {
              services.switchlang.seat = "seat1";
            };
            keydGroups = keydSys.config.systemd.services.keyd.serviceConfig.SupplementaryGroups;
            defaultRules = getSwitchlangRules defaultSys;
            keydRules = getSwitchlangRules keydSys;
            seat1Rules = getSwitchlangRules seat1Sys;
            userUnitText = defaultSys.config.systemd.user.units."switchlang.service".text;
          in
          assert nixpkgs.lib.assertMsg (
            defaultSys.config.services.switchlang.sessionTypes == [ "wayland" ]
          ) "default sessionTypes mismatch";
          assert nixpkgs.lib.assertMsg (
            builtins.hasAttr "switchlang" defaultSys.config.users.groups
            && defaultSys.config.users.users.switchlang.group == "switchlang"
            && defaultSys.config.systemd.services.switchlang-input.serviceConfig.Group == "switchlang-client"
          ) "default switchlang user/group configuration mismatch";
          assert nixpkgs.lib.assertMsg (
            defaultSys.config.users.users.switchlang.extraGroups == [ "switchlang-input" ]
          ) "default switchlang user extraGroups mismatch";
          assert nixpkgs.lib.assertMsg (nixpkgs.lib.hasInfix ''KERNEL=="uinput"'' defaultRules)
            "default udev rules missing uinput rule";
          assert nixpkgs.lib.assertMsg
            (nixpkgs.lib.hasInfix ''ENV{ID_SEAT}!="", ENV{ID_SEAT}!="seat0", GOTO="switchlang_private_end"'' defaultRules)
            "seat0 udev rule mismatch";
          assert nixpkgs.lib.assertMsg (
            defaultSys.config.systemd.services.switchlang-input.serviceConfig.RuntimeDirectory == "switchlang"
          ) "default switchlang-input RuntimeDirectory mismatch";
          assert nixpkgs.lib.assertMsg (
            defaultSys.config.systemd.user.services.switchlang.unitConfig.ConditionUser == "alice"
            && nixpkgs.lib.hasInfix "ConditionUser=alice" userUnitText
            &&
              defaultSys.config.systemd.user.services.switchlang.unitConfig.ConditionEnvironment
              == "HYPRLAND_INSTANCE_SIGNATURE"
            && nixpkgs.lib.hasInfix "ConditionEnvironment=HYPRLAND_INSTANCE_SIGNATURE" userUnitText
          ) "user service missing ConditionUser or ConditionEnvironment";
          assert nixpkgs.lib.assertMsg (builtins.all (g: builtins.elem g keydGroups) [
            "input"
            "uinput"
            "switchlang-input"
          ]) "keyd SupplementaryGroups missing required groups";
          assert nixpkgs.lib.assertMsg (builtins.all
            (g: builtins.elem g keydSys.config.users.users.switchlang.extraGroups)
            [
              "switchlang-input"
              "uinput"
            ]
          ) "uinput-enabled switchlang user extraGroups missing required groups";
          assert nixpkgs.lib.assertMsg (
            !(nixpkgs.lib.hasInfix ''KERNEL=="uinput"'' keydRules)
          ) "uinput-enabled udev rules must not manage /dev/uinput";
          assert nixpkgs.lib.assertMsg (
            keydSys.config.services.switchlang.keyboardName == "keyd virtual keyboard"
          ) "keyd default keyboardName mismatch";
          assert nixpkgs.lib.assertMsg (
            nixpkgs.lib.hasInfix ''ENV{ID_SEAT}!="seat1", GOTO="switchlang_private_end"'' seat1Rules
            && !(nixpkgs.lib.hasInfix ''ENV{ID_SEAT}!=""'' seat1Rules)
          ) "non-seat0 udev rule must not match unset ID_SEAT";
          pkgs.writeText "switchlang-module-eval" ''
            ${builtins.unsafeDiscardStringContext defaultSys.config.system.build.toplevel.drvPath}
            ${builtins.unsafeDiscardStringContext keydSys.config.system.build.toplevel.drvPath}
            ${builtins.unsafeDiscardStringContext seat1Sys.config.system.build.toplevel.drvPath}
          '';
      });

      nixosModules.default = import ./nix/module.nix;
      nixosModules.switchlang = self.nixosModules.default;
    };
}
