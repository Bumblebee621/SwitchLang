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

      checks = forAllSystems (
        system:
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
          defaultSys = evalSystem { };
          keydSys = evalSystem {
            hardware.uinput.enable = true;
            services.keyd.enable = true;
          };
          keydGroups = keydSys.config.systemd.services.keyd.serviceConfig.SupplementaryGroups;
          defaultRules = (builtins.head defaultSys.config.services.udev.packages).text;
          keydRules = (builtins.head keydSys.config.services.udev.packages).text;
        in
        assert nixpkgs.lib.assertMsg (
          defaultSys.config.users.users.switchlang.extraGroups == [ "switchlang-input" ]
        ) "default switchlang user extraGroups mismatch";
        assert nixpkgs.lib.assertMsg (nixpkgs.lib.hasInfix ''KERNEL=="uinput"'' defaultRules)
          "default udev rules missing uinput rule";
        assert nixpkgs.lib.assertMsg (
          defaultSys.config.systemd.services.switchlang-input.serviceConfig.RuntimeDirectory == "switchlang"
        ) "default switchlang-input RuntimeDirectory mismatch";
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
        {
          inherit (self.packages.${system}) switchlang;
          module-eval = pkgs.writeText "switchlang-module-eval" ''
            ${builtins.unsafeDiscardStringContext defaultSys.config.system.build.toplevel.drvPath}
            ${builtins.unsafeDiscardStringContext keydSys.config.system.build.toplevel.drvPath}
          '';
        }
      );

      nixosModules.default = import ./nix/module.nix;
      nixosModules.switchlang = self.nixosModules.default;
    };
}
